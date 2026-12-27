"""Per-request state, timing, execution-gate and retry helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import random
import time

from .config import Limits
from .stage import StageObserver


class LocalBusy(Exception):
    """The execution gate has no free execution or queue slot."""


class Admission:
    def __init__(self, gate: "ConcurrencyGate", admitted_at: float) -> None:
        self._gate = gate
        self.admitted_at = admitted_at
        self._released = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._gate.release()


class ConcurrencyGate:
    """One execution slot plus a bounded waiting queue.

    The queue includes requests that are waiting for execution.  A request that
    sees max_concurrent + max_queued already active/waiting is rejected before
    it consumes a wait slot.
    """

    def __init__(self, max_active: int, max_queued: int) -> None:
        self._max_active = max_active
        self._max_queued = max_queued
        self._active = 0
        self._waiting = 0
        self._condition = asyncio.Condition()

    async def acquire(self, timeout_seconds: float) -> Admission:
        wait_start = time.monotonic()
        deadline = wait_start + timeout_seconds
        async with self._condition:
            if self._active + self._waiting >= self._max_active + self._max_queued:
                raise LocalBusy()
            self._waiting += 1
            acquired = False
            try:
                while self._active >= self._max_active:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise LocalBusy()
                    try:
                        await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                    except TimeoutError as exc:
                        raise LocalBusy() from exc
                self._active += 1
                acquired = True
                self._waiting -= 1
                return Admission(self, time.monotonic())
            except BaseException:
                if not acquired:
                    self._waiting -= 1
                raise

    async def release(self) -> None:
        async with self._condition:
            if self._active > 0:
                self._active -= 1
            self._condition.notify_all()

    async def snapshot(self) -> tuple[int, int]:
        async with self._condition:
            return self._active, self._waiting


@dataclass
class AttemptState:
    number: int
    started_at: float
    header_at: float | None = None
    first_body_at: float | None = None
    # The HTTP status actually received for this attempt.  Unlike
    # upstream_status below, this is never replaced by a business error code.
    upstream_http_status: int | None = None
    upstream_status: int | None = None
    chars: int = 0
    finish_reason: str | None = None
    outcome: str = "in_progress"
    error_code: str | None = None
    error_origin: str | None = None
    sse_error_code: int | None = None
    sse_error_status: str | None = None
    native_finish: str | None = None
    prompt_block: str | None = None
    detail_types: tuple[str, ...] | None = None
    connection_mode: str = "unknown"
    connect_started_at: float | None = None
    connect_finished_at: float | None = None
    headers_sent_at: float | None = None
    stage: StageObserver = field(default_factory=StageObserver)
    last_network_at: float | None = None
    last_body_at: float | None = None
    max_network_gap_ms: float = 0.0
    max_body_gap_ms: float = 0.0
    cold_start: bool = False

    def mark_network(self, now: float) -> None:
        if self.last_network_at is not None:
            gap = (now - self.last_network_at) * 1000.0
            if gap > self.max_network_gap_ms:
                self.max_network_gap_ms = gap
        self.last_network_at = now

    def mark_body(self, now: float, chars: int) -> None:
        if self.first_body_at is None:
            self.first_body_at = now
        if self.last_body_at is not None:
            gap = (now - self.last_body_at) * 1000.0
            if gap > self.max_body_gap_ms:
                self.max_body_gap_ms = gap
        self.last_body_at = now
        self.chars += chars


@dataclass
class RequestState:
    rid: str
    ingress_at: float
    run_id: str | None = None
    started_at: str | None = None
    model: str | None = None
    stream: bool = True
    queue_at: float | None = None
    first_body_at: float | None = None
    first_write_at: float | None = None
    chars: int = 0
    finish_reason: str | None = None
    outcome: str = "in_progress"
    error_code: str | None = None
    status_source: str = "local"
    cancel_source: str | None = None
    upstream_status: int | None = None
    last_network_at: float | None = None
    last_body_at: float | None = None
    max_network_gap_ms: float = 0.0
    max_body_gap_ms: float = 0.0
    attempts: list[AttemptState] = field(default_factory=list)
    input_chars: int | None = None
    message_count: int | None = None
    max_output_tokens: int | None = None
    client_max_output_tokens: int | None = None
    output_budget_enabled: bool = False
    output_budget_applied: bool = False
    history_cleanup: str = "off"
    cleanup_removed_blocks: int = 0
    cleanup_saved_chars: int = 0
    cleanup_result: str = "off"
    prompt_skip_reason: str | None = None
    prompt_injections: int | None = None
    downstream_http_status: int | None = None

    def mark_network(self, now: float) -> None:
        if self.last_network_at is not None:
            gap = (now - self.last_network_at) * 1000.0
            if gap > self.max_network_gap_ms:
                self.max_network_gap_ms = gap
        self.last_network_at = now

    def mark_body(self, now: float, chars: int) -> None:
        if self.first_body_at is None:
            self.first_body_at = now
        if self.last_body_at is not None:
            gap = (now - self.last_body_at) * 1000.0
            if gap > self.max_body_gap_ms:
                self.max_body_gap_ms = gap
        self.last_body_at = now
        self.chars += chars

    def remaining_first_body(self, limits: Limits, now: float) -> float:
        return self.ingress_at + limits.first_body_budget_seconds - now

    def remaining_total(self, limits: Limits, now: float) -> float:
        return self.ingress_at + limits.request_total_timeout_seconds - now


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Return delay seconds for a valid Retry-After, else None.

    Non-negative numeric values are seconds.  An HTTP-date is converted to a
    delay from the current wall clock.  Invalid or negative values are ignored.
    """

    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if math.isfinite(seconds):
        return max(0.0, seconds) if seconds >= 0 else None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    current = datetime.now(timezone.utc) if now is None else datetime.fromtimestamp(now, timezone.utc)
    return max(0.0, (parsed - current).total_seconds())


def choose_retry_delay(
    retry_after_value: str | None,
    *,
    minimum: float,
    maximum: float,
    now: float | None = None,
) -> float:
    retry_after = parse_retry_after(retry_after_value, now=now)
    if retry_after is not None:
        return retry_after
    return random.uniform(minimum, maximum)

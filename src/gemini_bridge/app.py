"""Gemini Bridge 1.0 HTTP application and request lifecycle."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import hmac
import json
import os
import secrets
import time
from typing import Any

import aiohttp
from aiohttp import web

from . import adapter
from . import __version__ as VERSION
from .adapter import RequestValidationError
from .config import BridgeConfig, Limits
from .metrics import Metrics
from .session import (
    Admission,
    AttemptState,
    ConcurrencyGate,
    LocalBusy,
    RequestState,
    choose_retry_delay,
)
from .stream import (
    ClientDisconnected,
    DownstreamTimeout,
    DownstreamWriter,
    SSEParser,
)
from .stage import StageObserver
from .lifecycle import process_identity

SERVICE = "gemini-bridge"


@dataclass
class AttemptResult:
    committed: bool
    outcome: str
    error_code: str | None = None
    finish_reason: str | None = None


class PreCommitFailure(Exception):
    def __init__(
        self,
        code: str,
        *,
        status: int,
        error_status: int | None = None,
        retry_after: str | None = None,
        retryable_503: bool = False,
        error_origin: str | None = None,
        sse_error_code: int | None = None,
        sse_error_status: str | None = None,
        native_finish: str | None = None,
        prompt_block: str | None = None,
        detail_types: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.error_status = error_status
        self.retry_after = retry_after
        self.retryable_503 = retryable_503
        self.error_origin = error_origin
        self.sse_error_code = sse_error_code
        self.sse_error_status = sse_error_status
        self.native_finish = native_finish
        self.prompt_block = prompt_block
        self.detail_types = detail_types


def _error_response(
    status: int,
    code: str,
    message: str,
    *,
    state: RequestState | None = None,
) -> web.Response:
    if state is not None:
        state.downstream_http_status = status
    return web.json_response(
        {"error": {"message": message, "type": "bridge_error", "code": code}},
        status=status,
    )


def _error_message(code: str) -> str:
    return {
        "first_body_timeout": "upstream produced no body before the first-body budget",
        "header_timeout": "upstream response headers timed out",
        "upstream_body_idle": "upstream body made no content progress before the idle limit",
        "request_total_timeout": "request exceeded its total time budget",
        "upstream_eof": "upstream stream ended without a valid terminal event",
        "upstream_eof_partial_event": "upstream ended in a partial SSE event without a terminal event",
        "upstream_connect_error": "upstream connection failed",
        "upstream_read_error": "upstream stream read failed",
        "upstream_invalid_event": "upstream returned an invalid SSE event",
        "upstream_invalid_response": "upstream returned an unsupported response part",
        "unsupported_tool_call": "upstream returned an unsupported tool call",
        "upstream_503": "upstream is unavailable",
        "upstream_429": "upstream is rate limited",
        "upstream_502": "upstream gateway error",
    }.get(code, "upstream request failed")


async def _trace_connection_create_start(
    session: Any, trace_config_ctx: Any, params: Any
) -> None:
    del session, params
    state = getattr(trace_config_ctx, "trace_request_ctx", None)
    if state is None:
        return
    if getattr(state, "connection_mode", None) == "reused":
        return
    state.connection_mode = "new"
    if getattr(state, "connect_started_at", None) is None:
        state.connect_started_at = time.monotonic()


async def _trace_connection_create_end(
    session: Any, trace_config_ctx: Any, params: Any
) -> None:
    del session, params
    state = getattr(trace_config_ctx, "trace_request_ctx", None)
    if state is None:
        return
    if getattr(state, "connect_started_at", None) is not None:
        state.connect_finished_at = time.monotonic()


async def _trace_connection_reuseconn(
    session: Any, trace_config_ctx: Any, params: Any
) -> None:
    del session, params
    state = getattr(trace_config_ctx, "trace_request_ctx", None)
    if state is None:
        return
    state.connection_mode = "reused"
    state.connect_started_at = None
    state.connect_finished_at = None


async def _trace_request_headers_sent(
    session: Any, trace_config_ctx: Any, params: Any
) -> None:
    del session, params
    state = getattr(trace_config_ctx, "trace_request_ctx", None)
    if state is None:
        return
    state.headers_sent_at = time.monotonic()


class BridgeService:
    def __init__(self, config: BridgeConfig, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or secrets.token_hex(8)
        self.process_start = process_identity(os.getpid())
        self._metrics = Metrics(config.logging)
        self._gate = ConcurrencyGate(
            config.limits.max_concurrent_generation,
            config.limits.max_queued,
        )
        self._client: aiohttp.ClientSession | None = None
        self._upstream_attempt_seen = False
        self._trace_config = aiohttp.TraceConfig()
        self._trace_config.on_connection_create_start.append(
            _trace_connection_create_start
        )
        self._trace_config.on_connection_create_end.append(
            _trace_connection_create_end
        )
        self._trace_config.on_connection_reuseconn.append(
            _trace_connection_reuseconn
        )
        self._trace_config.on_request_headers_sent.append(
            _trace_request_headers_sent
        )
        self._app = web.Application(
            client_max_size=config.server.max_request_bytes,
            handler_args={"handler_cancellation": True},
        )
        self._app.router.add_get("/health", self._health)
        self._app.router.add_get("/v1/models", self._models)
        self._app.router.add_post("/v1/chat/completions", self._chat)
        self._app.on_startup.append(self._startup)
        self._app.on_shutdown.append(self._shutdown)

    @property
    def app(self) -> web.Application:
        return self._app

    async def startup(self) -> None:
        if self._client is not None:
            return
        connector_kwargs: dict[str, Any] = {"limit": 16}
        keepalive_seconds = self.config.performance.keepalive_seconds
        if keepalive_seconds is not None:
            connector_kwargs["keepalive_timeout"] = keepalive_seconds
        connector = aiohttp.TCPConnector(**connector_kwargs)
        # No environment-derived proxy: config.upstream.proxy_url is passed
        # explicitly on every upstream request.
        self._client = aiohttp.ClientSession(
            connector=connector,
            trust_env=False,
            json_serialize=lambda obj: json.dumps(
                obj, ensure_ascii=False, separators=(",", ":")
            ),
            timeout=aiohttp.ClientTimeout(total=None),
            trace_configs=[self._trace_config],
        )

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
        self._metrics.close()

    async def _startup(self, app: web.Application) -> None:
        del app
        await self.startup()

    async def _shutdown(self, app: web.Application) -> None:
        del app
        await self.shutdown()

    def _authorized(self, request: web.Request) -> bool:
        header = request.headers.get("Authorization", "")
        scheme, separator, supplied = header.partition(" ")
        if not separator or scheme.lower() != "bearer":
            return False
        return hmac.compare_digest(
            supplied.strip().encode("utf-8"),
            self.config.server.access_token.encode("utf-8"),
        )

    async def _health(self, request: web.Request) -> web.Response:
        del request
        active, queued = await self._gate.snapshot()
        return web.json_response(
            {
                "ok": True,
                "service": SERVICE,
                "version": VERSION,
                "run_id": self.run_id,
                "pid": os.getpid(),
                "process_start": self.process_start,
                "active_generations": active,
                "queued_requests": queued,
                "models": list(self.config.upstream.models),
            }
        )

    async def _models(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return _error_response(401, "invalid_access_token", "invalid access token")
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": 0,
                        "owned_by": "gemini-bridge",
                    }
                    for model in self.config.upstream.models
                ],
            }
        )

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        ingress = time.monotonic()
        rid = secrets.token_hex(8)
        state = RequestState(
            rid=rid,
            ingress_at=ingress,
            run_id=self.run_id,
            started_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
        )
        admission: Admission | None = None
        writer: DownstreamWriter | None = None
        try:
            if not self._authorized(request):
                state.outcome = "error"
                state.error_code = "invalid_access_token"
                return _error_response(
                    401,
                    "invalid_access_token",
                    "invalid access token",
                    state=state,
                )

            try:
                raw = await request.read()
            except asyncio.CancelledError:
                raise
            try:
                body = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                state.outcome = "error"
                state.error_code = "invalid_json"
                state.status_source = "local"
                return _error_response(
                    400,
                    "invalid_json",
                    "request body is not valid JSON",
                    state=state,
                )

            if isinstance(body, dict) and isinstance(body.get("model"), str):
                state.model = body["model"]
            try:
                prepared = adapter.build_gemini_request(
                    body,
                    self.config.upstream.models,
                    immersive=self.config.roleplay.immersive,
                    length_strategy=self.config.roleplay.length_strategy,
                    output_budget_tokens=self.config.roleplay.output_budget_tokens,
                    history_cleanup=self.config.roleplay.history_cleanup,
                )
            except RequestValidationError as exc:
                state.outcome = "error"
                state.error_code = exc.code
                state.status_source = "local"
                try:
                    self._metrics.request_shape(
                        rid=rid,
                        error_code=exc.code,
                        classification="local_error",
                        shape=adapter.describe_request_shape(body),
                    )
                except Exception:
                    pass
                return _error_response(
                    exc.status,
                    exc.code,
                    exc.message,
                    state=state,
                )

            state.model = prepared.model
            state.input_chars = prepared.input_chars
            state.message_count = prepared.message_count
            state.max_output_tokens = prepared.max_output_tokens
            state.client_max_output_tokens = prepared.client_max_output_tokens
            state.output_budget_enabled = prepared.output_budget_enabled
            state.output_budget_applied = prepared.output_budget_applied
            state.history_cleanup = prepared.history_cleanup
            state.cleanup_removed_blocks = prepared.cleanup_removed_blocks
            state.cleanup_saved_chars = prepared.cleanup_saved_chars
            state.cleanup_result = prepared.cleanup_result
            state.prompt_skip_reason = prepared.prompt_skip_reason
            state.prompt_injections = prepared.prompt_injections

            try:
                admission = await self._gate.acquire(self.config.limits.queue_wait_seconds)
            except LocalBusy:
                state.outcome = "local_busy"
                state.error_code = "local_busy"
                state.status_source = "local"
                return _error_response(
                    429,
                    "local_busy",
                    "local bridge is busy",
                    state=state,
                )
            state.queue_at = admission.admitted_at

            writer = DownstreamWriter(
                request,
                model=prepared.model,
                rid=rid,
                heartbeat_interval=self.config.limits.heartbeat_interval_seconds,
                total_deadline=(
                    state.ingress_at
                    + self.config.limits.request_total_timeout_seconds
                ),
            )
            return await self._run_generation(
                request, prepared, state, writer
            )
        except asyncio.CancelledError:
            state.cancel_source = "client_disconnect"
            state.outcome = "cancelled"
            if state.error_code is None:
                state.error_code = "cancelled"
            if writer is not None and writer.started:
                state.downstream_http_status = writer.response.status
            raise
        except ClientDisconnected:
            state.cancel_source = "client_disconnect"
            state.outcome = "cancelled"
            if state.error_code is None:
                state.error_code = "cancelled"
            if writer is not None and writer.started:
                state.downstream_http_status = writer.response.status
                return writer.response
            return _error_response(
                499,
                "client_disconnected",
                "client disconnected",
                state=state,
            )
        except Exception:
            # Never leak upstream exception text or request content.
            state.outcome = "error"
            state.error_code = "internal_error"
            state.status_source = "local"
            if writer is not None and writer.started:
                try:
                    await writer.error("internal_error")
                except ClientDisconnected:
                    pass
                state.downstream_http_status = writer.response.status
                return writer.response
            return _error_response(
                500,
                "internal_error",
                "internal bridge error",
                state=state,
            )
        finally:
            if admission is not None:
                try:
                    await admission.release()
                except Exception:
                    pass
            try:
                self._record_request(state, writer)
            except Exception:
                pass

    async def _run_generation(
        self,
        request: web.Request,
        prepared: adapter.PreparedRequest,
        state: RequestState,
        writer: DownstreamWriter,
    ) -> web.StreamResponse:
        limits = self.config.limits
        max_attempts = 1 + max(limits.auto_retry_503, limits.retry_transient)
        attempt_number = 0
        while attempt_number < max_attempts:
            attempt_number += 1
            attempt = AttemptState(number=attempt_number, started_at=time.monotonic())
            if not self._upstream_attempt_seen:
                attempt.cold_start = True
                self._upstream_attempt_seen = True
            state.attempts.append(attempt)
            try:
                try:
                    result = await self._attempt_once(prepared, state, attempt, writer)
                except PreCommitFailure as failure:
                    self._apply_failure_diagnostics(attempt, failure)
                    attempt.outcome = "error"
                    attempt.error_code = failure.code
                    attempt.upstream_status = failure.error_status
                    state.upstream_status = (
                        failure.error_status
                        if failure.error_status is not None
                        else state.upstream_status
                    )
                    state.status_source = "upstream"
                    now = time.monotonic()
                    remaining = min(
                        state.remaining_first_body(limits, now),
                        state.remaining_total(limits, now),
                    )
                    # Share a single retry across all eligible failures.
                    transient = failure.code in {
                        "upstream_connect_error", "upstream_read_error",
                        "upstream_eof", "upstream_eof_partial_event",
                    } or attempt.upstream_http_status in (502, 504)
                    should_retry = (
                        not writer.start_attempted
                        and ((failure.retryable_503 and limits.auto_retry_503)
                             or (transient and limits.retry_transient))
                        and attempt_number < max_attempts
                        and remaining > 0
                    )
                    if should_retry:
                        delay = choose_retry_delay(
                            failure.retry_after,
                            minimum=limits.retry_backoff_min_seconds,
                            maximum=limits.retry_backoff_max_seconds,
                            now=time.time(),
                        )
                        if delay < remaining:
                            await asyncio.sleep(delay)
                            continue
                    self._set_final_failure(state, failure)
                    return _error_response(
                        failure.status,
                        failure.code,
                        _error_message(failure.code),
                        state=state,
                    )

                attempt.finish_reason = result.finish_reason
                if result.outcome == "ok":
                    state.outcome = "ok"
                    state.error_code = None
                    state.finish_reason = result.finish_reason
                else:
                    state.outcome = "error"
                    state.error_code = result.error_code
                state.status_source = "upstream"
                state.downstream_http_status = writer.response.status
                return writer.response

            except ClientDisconnected:
                attempt.error_origin = "client"
                attempt.outcome = "cancelled"
                attempt.error_code = "client_disconnect"
                raise
            except DownstreamTimeout:
                attempt.error_origin = "local"
                attempt.outcome = "error"
                attempt.error_code = "request_total_timeout"
                state.outcome = "error"
                state.error_code = "request_total_timeout"
                state.status_source = "local"
                writer.abort()
                if writer.start_attempted:
                    state.downstream_http_status = writer.response.status
                    return writer.response
                return _error_response(
                    504,
                    "request_total_timeout",
                    _error_message("request_total_timeout"),
                    state=state,
                )
            except asyncio.CancelledError:
                attempt.error_origin = "client"
                attempt.outcome = "cancelled"
                attempt.error_code = "cancelled"
                if writer.started:
                    state.downstream_http_status = writer.response.status
                raise
            except Exception:
                attempt.error_origin = "unknown"
                attempt.outcome = "error"
                attempt.error_code = "internal_error"
                state.outcome = "error"
                state.error_code = "internal_error"
                state.status_source = "local"
                if writer.started:
                    try:
                        await writer.error("internal_error")
                    except ClientDisconnected:
                        pass
                    state.downstream_http_status = writer.response.status
                    return writer.response
                return _error_response(
                    500,
                    "internal_error",
                    "internal bridge error",
                    state=state,
                )
            finally:
                try:
                    self._record_attempt(state, attempt, writer)
                except Exception:
                    # Diagnostics must not change forwarding or gate release.
                    pass
        raise RuntimeError("unreachable")

    def _set_final_failure(self, state: RequestState, failure: PreCommitFailure) -> None:
        state.outcome = "error"
        state.error_code = failure.code
        state.status_source = "upstream"

    @staticmethod
    def _origin_for_code(code: str) -> str:
        if code in {
            "header_timeout",
            "first_body_timeout",
            "upstream_body_idle",
            "request_total_timeout",
        }:
            return "local"
        if code in {
            "upstream_eof",
            "upstream_eof_partial_event",
            "upstream_connect_error",
            "upstream_read_error",
        }:
            return "transport"
        if code in {
            "upstream_invalid_event",
            "upstream_invalid_response",
            "unsupported_response_part",
            "unsupported_tool_call",
        }:
            return "sse"
        if code.startswith("upstream_"):
            return "http"
        return "unknown"

    def _apply_failure_diagnostics(
        self, attempt: AttemptState, failure: PreCommitFailure
    ) -> None:
        attempt.error_origin = failure.error_origin or self._origin_for_code(failure.code)
        attempt.sse_error_code = failure.sse_error_code
        attempt.sse_error_status = failure.sse_error_status
        if failure.native_finish is not None:
            attempt.native_finish = failure.native_finish
        if failure.prompt_block is not None:
            attempt.prompt_block = failure.prompt_block
        attempt.detail_types = failure.detail_types

    @staticmethod
    def _apply_event_error_diagnostics(
        attempt: AttemptState, event: adapter.AdapterEvent
    ) -> None:
        attempt.error_origin = event.error_origin or "sse"
        attempt.sse_error_code = event.sse_error_code
        attempt.sse_error_status = event.sse_error_status
        attempt.native_finish = event.native_finish
        attempt.prompt_block = event.prompt_block
        attempt.detail_types = event.detail_types

    async def _attempt_once(
        self,
        prepared: adapter.PreparedRequest,
        state: RequestState,
        attempt: AttemptState,
        writer: DownstreamWriter,
    ) -> AttemptResult:
        limits = self.config.limits
        if self._client is None:
            raise PreCommitFailure("upstream_connect_error", status=502)

        now = time.monotonic()
        # Pick the earliest absolute deadline once, before waiting.  The
        # header budget is per attempt; first-body and total budgets run from
        # ingress.  If the wait expires, use this saved reason rather than
        # recalculating it with stale/fresh budget windows.
        deadline, timeout_code = min(
            (
                (
                    attempt.started_at + limits.connect_header_timeout_seconds,
                    "header_timeout",
                ),
                (
                    state.ingress_at + limits.first_body_budget_seconds,
                    "first_body_timeout",
                ),
                (
                    state.ingress_at + limits.request_total_timeout_seconds,
                    "request_total_timeout",
                ),
            ),
            key=lambda item: item[0],
        )
        remaining = deadline - now
        if remaining <= 0:
            raise PreCommitFailure(timeout_code, status=504)

        response: aiohttp.ClientResponse | None = None
        heartbeat_task: asyncio.Task[None] | None = None
        try:
            try:
                response = await asyncio.wait_for(
                    self._client.post(
                        adapter.stream_url(self.config.upstream, prepared.model),
                        json=prepared.payload,
                        headers={
                            "x-goog-api-key": self.config.upstream.api_key,
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream",
                            "Accept-Encoding": "identity",
                        },
                        proxy=self.config.upstream.proxy_url,
                        allow_redirects=False,
                        trace_request_ctx=attempt,
                    ),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                raise PreCommitFailure(timeout_code, status=504) from exc
            except aiohttp.ClientError as exc:
                raise PreCommitFailure("upstream_connect_error", status=502) from exc

            attempt.header_at = time.monotonic()
            attempt.upstream_http_status = response.status
            attempt.upstream_status = response.status
            state.upstream_status = response.status
            if response.status < 200 or response.status >= 300:
                retry_after = response.headers.get("Retry-After")
                if response.status == 503:
                    raise PreCommitFailure(
                        "upstream_503",
                        status=503,
                        error_status=503,
                        retry_after=retry_after,
                        retryable_503=True,
                    )
                if 400 <= response.status <= 599:
                    raise PreCommitFailure(
                        f"upstream_{response.status}",
                        status=response.status,
                        error_status=response.status,
                        retry_after=retry_after,
                    )
                raise PreCommitFailure(
                    "upstream_502",
                    status=502,
                    error_status=502,
                )

            parser = SSEParser()
            iterator = response.content.iter_any()
            while True:
                now = time.monotonic()
                remaining_total = state.remaining_total(limits, now)
                if remaining_total <= 0:
                    return await self._finish_error_after_commit(
                        state, attempt, writer, "request_total_timeout"
                    )

                if not writer.started:
                    remaining_first = state.remaining_first_body(limits, now)
                    if remaining_first <= 0:
                        raise PreCommitFailure("first_body_timeout", status=504)
                    wait_timeout = min(remaining_first, remaining_total)
                else:
                    idle_from = attempt.last_body_at
                    if idle_from is None:
                        idle_from = now
                    remaining_idle = (
                        idle_from + limits.body_idle_timeout_seconds - now
                    )
                    if remaining_idle <= 0:
                        return await self._finish_error_after_commit(
                            state, attempt, writer, "upstream_body_idle"
                        )
                    wait_timeout = min(remaining_idle, remaining_total)

                try:
                    chunk = await asyncio.wait_for(anext(iterator), timeout=wait_timeout)
                except StopAsyncIteration:
                    parser.finish()
                    pending = parser.has_pending_event or parser.has_partial_utf8
                    if writer.started:
                        code = "upstream_eof_partial_event" if pending else "upstream_eof"
                        return await self._finish_error_after_commit(
                            state, attempt, writer, code
                        )
                    code = "upstream_eof_partial_event" if pending else "upstream_eof"
                    raise PreCommitFailure(code, status=502)
                except TimeoutError as exc:
                    now = time.monotonic()
                    if writer.started:
                        if state.remaining_total(limits, now) <= 0:
                            code = "request_total_timeout"
                        else:
                            code = "upstream_body_idle"
                        return await self._finish_error_after_commit(
                            state, attempt, writer, code
                        )
                    if state.remaining_first_body(limits, now) <= 0:
                        code = "first_body_timeout"
                    else:
                        code = "request_total_timeout"
                    raise PreCommitFailure(code, status=504) from exc
                except (aiohttp.ClientError, OSError) as exc:
                    if writer.started:
                        return await self._finish_error_after_commit(
                            state, attempt, writer, "upstream_read_error"
                        )
                    raise PreCommitFailure("upstream_read_error", status=502) from exc

                now = time.monotonic()
                attempt.mark_network(now)
                state.mark_network(now)

                for event_data in parser.feed(chunk):
                    if not event_data.strip():
                        continue
                    if event_data == "[DONE]":
                        # Gemini native streams end with finishReason.  A bare
                        # [DONE] is not a substitute for an explicit terminal.
                        continue
                    try:
                        data = json.loads(event_data)
                    except json.JSONDecodeError as exc:
                        if writer.started:
                            return await self._finish_error_after_commit(
                                state, attempt, writer, "upstream_invalid_event"
                            )
                        raise PreCommitFailure("upstream_invalid_event", status=502) from exc

                    for event in adapter.parse_gemini_event(data):
                        if event.kind == "text":
                            now = time.monotonic()
                            attempt.mark_body(now, len(event.text))
                            state.mark_body(now, len(event.text))
                            if not writer.started:
                                await writer.start()
                                heartbeat_task = asyncio.create_task(
                                    writer.heartbeat_loop()
                                )
                            await writer.content(event.text, first=attempt.chars == len(event.text))
                            try:
                                attempt.stage.feed(event.text)
                            except Exception:
                                attempt.stage.mark_unknown()
                        elif event.kind == "finish":
                            assert event.finish_reason is not None
                            attempt.native_finish = event.native_finish
                            attempt.prompt_block = event.prompt_block
                            attempt.finish_reason = event.finish_reason
                            state.finish_reason = event.finish_reason
                            if not writer.started:
                                await writer.start()
                                heartbeat_task = asyncio.create_task(
                                    writer.heartbeat_loop()
                                )
                            await writer.finish(event.finish_reason)
                            attempt.outcome = "ok"
                            return AttemptResult(
                                committed=True,
                                outcome="ok",
                                finish_reason=event.finish_reason,
                            )
                        elif event.kind == "error":
                            code = event.error_code or "upstream_502"
                            self._apply_event_error_diagnostics(attempt, event)
                            if writer.started:
                                attempt.outcome = "error"
                                attempt.error_code = code
                                await writer.error(code)
                                return AttemptResult(
                                    committed=True,
                                    outcome="error",
                                    error_code=code,
                                )
                            raise PreCommitFailure(
                                code,
                                status=event.error_status or 502,
                                error_status=event.error_status,
                                retryable_503=event.retryable_503,
                                error_origin=event.error_origin or "sse",
                                sse_error_code=event.sse_error_code,
                                sse_error_status=event.sse_error_status,
                                native_finish=event.native_finish,
                                prompt_block=event.prompt_block,
                                detail_types=event.detail_types,
                            )
                        elif event.kind == "noop":
                            continue

            # The loop always returns through StopAsyncIteration or an error.

        except ClientDisconnected:
            attempt.error_origin = "client"
            attempt.outcome = "cancelled"
            attempt.error_code = "client_disconnect"
            raise
        except DownstreamTimeout:
            attempt.error_origin = "local"
            attempt.outcome = "error"
            attempt.error_code = "request_total_timeout"
            raise
        except asyncio.CancelledError:
            attempt.error_origin = "client"
            attempt.outcome = "cancelled"
            attempt.error_code = "cancelled"
            raise
        except PreCommitFailure:
            raise
        except (aiohttp.ClientError, OSError) as exc:
            raise PreCommitFailure(
                "upstream_read_error", status=502, error_origin="transport"
            ) from exc
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except (asyncio.CancelledError, Exception):
                    pass
            if response is not None:
                response.close()

    async def _finish_error_after_commit(
        self,
        state: RequestState,
        attempt: AttemptState,
        writer: DownstreamWriter,
        code: str,
    ) -> AttemptResult:
        attempt.outcome = "error"
        attempt.error_code = code
        if attempt.error_origin is None:
            attempt.error_origin = self._origin_for_code(code)
        await writer.error(code)
        return AttemptResult(committed=True, outcome="error", error_code=code)

    def _record_attempt(
        self,
        state: RequestState,
        attempt: AttemptState,
        writer: DownstreamWriter | None,
    ) -> None:
        if attempt.outcome == "in_progress":
            attempt.outcome = "error"
            if attempt.error_code is None:
                attempt.error_code = "internal_error"
        now = time.monotonic()
        record: dict[str, Any] = {
            "rid": state.rid,
            "run_id": state.run_id,
            "started_at": state.started_at,
            "version": VERSION,
            "model": state.model,
            "attempt": attempt.number,
            "upstream_status": attempt.upstream_status,
            "upstream_http_status": attempt.upstream_http_status,
            "header_ms": self._ms_since(attempt.header_at, state.ingress_at),
            "first_body_ms": self._ms_since(attempt.first_body_at, state.ingress_at),
            "chars": attempt.chars,
            "finish_reason": attempt.finish_reason,
            "outcome": attempt.outcome,
            "error_code": attempt.error_code,
            "error_origin": attempt.error_origin,
            "sse_error_code": attempt.sse_error_code,
            "sse_error_status": attempt.sse_error_status,
            "native_finish": attempt.native_finish,
            "prompt_block": attempt.prompt_block,
            "detail_types": attempt.detail_types,
            "last_stage": attempt.stage.last_stage,
            "seen_npc": attempt.stage.seen_npc,
            "seen_scene": attempt.stage.seen_scene,
            "partial_marker": attempt.stage.partial_marker,
            "written_chars": attempt.stage.written_chars,
            "body_chars": attempt.stage.snapshot().body_chars,
            "body_count_quality": attempt.stage.snapshot().body_count_quality,
            "connection_mode": attempt.connection_mode,
            "connect_ms": (
                round((attempt.connect_finished_at - attempt.connect_started_at) * 1000.0, 2)
                if attempt.connect_started_at is not None
                and attempt.connect_finished_at is not None
                else None
            ),
            "headers_sent_ms": self._ms_since(
                attempt.headers_sent_at, state.ingress_at
            ),
            "header_limit_s": self.config.limits.connect_header_timeout_seconds,
            "length_mode": self.config.roleplay.length_mode,
            "input_chars": state.input_chars,
            "message_count": state.message_count,
            "cold_start": attempt.cold_start,
            "max_output_tokens": state.max_output_tokens,
            "client_max_output_tokens": state.client_max_output_tokens,
            "output_budget_enabled": state.output_budget_enabled,
            "output_budget_applied": state.output_budget_applied,
            "history_cleanup": state.history_cleanup,
            "cleanup_removed_blocks": state.cleanup_removed_blocks,
            "cleanup_saved_chars": state.cleanup_saved_chars,
            "cleanup_result": state.cleanup_result,
            "prompt_skip_reason": state.prompt_skip_reason,
            "prompt_injections": state.prompt_injections,
            "keepalive_seconds": self.config.performance.keepalive_seconds,
            "immersive": self.config.roleplay.immersive,
            "last_write_gap_ms": (
                round((now - attempt.stage.last_write_at) * 1000.0, 2)
                if attempt.stage.last_write_at is not None
                else None
            ),
            "max_body_gap_ms": round(attempt.max_body_gap_ms, 2),
            "max_network_gap_ms": round(attempt.max_network_gap_ms, 2),
            "total_ms": round((now - state.ingress_at) * 1000.0, 2),
        }
        self._metrics.attempt(**record)

    def _record_request(
        self,
        state: RequestState,
        writer: DownstreamWriter | None,
    ) -> None:
        now = time.monotonic()
        committed = bool(writer and writer.started)
        finish_reason = state.finish_reason
        last_attempt = state.attempts[-1] if state.attempts else None
        stage = (last_attempt.stage if last_attempt else StageObserver()).snapshot()
        if state.outcome == "in_progress":
            state.outcome = "error"
            state.error_code = state.error_code or "internal_error"
        record: dict[str, Any] = {
            "rid": state.rid,
            "run_id": state.run_id,
            "started_at": state.started_at,
            "version": VERSION,
            "model": state.model,
            "stream": state.stream,
            "queue_ms": self._ms_since(state.queue_at, state.ingress_at),
            "upstream_status": state.upstream_status,
            "upstream_http_status": (
                state.attempts[-1].upstream_http_status if state.attempts else None
            ),
            "error_origin": last_attempt.error_origin if last_attempt else None,
            "sse_error_code": last_attempt.sse_error_code if last_attempt else None,
            "sse_error_status": (
                last_attempt.sse_error_status if last_attempt else None
            ),
            "native_finish": last_attempt.native_finish if last_attempt else None,
            "prompt_block": last_attempt.prompt_block if last_attempt else None,
            "detail_types": last_attempt.detail_types if last_attempt else None,
            "last_stage": stage.last_stage,
            "seen_npc": stage.seen_npc,
            "seen_scene": stage.seen_scene,
            "partial_marker": stage.partial_marker,
            "written_chars": stage.written_chars,
            "body_chars": stage.body_chars,
            "body_count_quality": stage.body_count_quality,
            "connection_mode": (
                last_attempt.connection_mode if last_attempt else "unknown"
            ),
            "connect_ms": (
                round(
                    (last_attempt.connect_finished_at - last_attempt.connect_started_at)
                    * 1000.0,
                    2,
                )
                if last_attempt is not None
                and last_attempt.connect_started_at is not None
                and last_attempt.connect_finished_at is not None
                else None
            ),
            "headers_sent_ms": (
                self._ms_since(last_attempt.headers_sent_at, state.ingress_at)
                if last_attempt is not None
                else None
            ),
            "header_limit_s": self.config.limits.connect_header_timeout_seconds,
            "length_mode": self.config.roleplay.length_mode,
            "input_chars": state.input_chars,
            "message_count": state.message_count,
            "cold_start": any(attempt.cold_start for attempt in state.attempts),
            "max_output_tokens": state.max_output_tokens,
            "client_max_output_tokens": state.client_max_output_tokens,
            "output_budget_enabled": state.output_budget_enabled,
            "output_budget_applied": state.output_budget_applied,
            "history_cleanup": state.history_cleanup,
            "cleanup_removed_blocks": state.cleanup_removed_blocks,
            "cleanup_saved_chars": state.cleanup_saved_chars,
            "cleanup_result": state.cleanup_result,
            "prompt_skip_reason": state.prompt_skip_reason,
            "prompt_injections": state.prompt_injections,
            "keepalive_seconds": self.config.performance.keepalive_seconds,
            "immersive": self.config.roleplay.immersive,
            "last_write_gap_ms": (
                round((now - stage.last_write_at) * 1000.0, 2)
                if stage.last_write_at is not None
                else None
            ),
            "status_source": state.status_source,
            "first_body_ms": self._ms_since(state.first_body_at, state.ingress_at),
            "header_ms": self._ms_since(
                state.attempts[-1].header_at if state.attempts else None,
                state.ingress_at,
            ),
            "first_write_ms": self._ms_since(
                writer.first_write_at if writer is not None else None,
                state.ingress_at,
            ),
            "max_body_gap_ms": round(state.max_body_gap_ms, 2),
            "max_network_gap_ms": round(state.max_network_gap_ms, 2),
            "chars": state.chars,
            "finish_reason": finish_reason,
            "outcome": state.outcome,
            "error_code": state.error_code,
            "cancel_source": state.cancel_source,
            "total_ms": round((now - state.ingress_at) * 1000.0, 2),
            "attempts": len(state.attempts),
            "committed": committed,
            "downstream_http_status": state.downstream_http_status,
            "empty": bool(
                state.outcome == "ok" and state.chars == 0 and finish_reason is not None
            ),
            "classification": self._classification(state),
        }
        self._metrics.request(**record)

    @staticmethod
    def _classification(state: RequestState) -> str:
        if state.outcome == "ok":
            return "normal"
        if state.outcome == "cancelled":
            return "client_cancel"
        if state.error_code == "upstream_503":
            return "upstream_503"
        if state.error_code in {
            "header_timeout",
            "first_body_timeout",
            "upstream_body_idle",
            "request_total_timeout",
        }:
            return "local_timeout"
        if state.error_code in {"upstream_eof", "upstream_eof_partial_event"}:
            return "upstream_eof"
        if state.status_source == "upstream":
            return "upstream_error"
        return "local_error"

    @staticmethod
    def _ms_since(timestamp: float | None, origin: float) -> float | None:
        if timestamp is None:
            return None
        return round((timestamp - origin) * 1000.0, 2)


def create_app(config: BridgeConfig) -> web.Application:
    return BridgeService(config).app

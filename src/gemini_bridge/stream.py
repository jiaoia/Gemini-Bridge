"""SSE increment parsing and a single-writer OpenAI-compatible downstream."""

from __future__ import annotations

import asyncio
import codecs
import json
import time
from typing import Any

import aiohttp
from aiohttp import web


class ClientDisconnected(Exception):
    """The downstream connection is no longer writable."""


class DownstreamTimeout(Exception):
    """The request-level deadline expired while writing downstream."""


class SSEParser:
    """Incremental Server-Sent Events framing parser.

    - holds bytes until complete UTF-8 characters are available;
    - accepts LF, CRLF and CR line endings across chunks;
    - joins multiple data fields with LF and dispatches on a blank line;
    - ignores comments and non-data fields;
    - discards an event at EOF if its terminating blank line never arrived.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._buffer = ""
        self._data: list[str] = []
        self._first_text = True
        self._closed = False
        self._skip_lf = False

    def _take_line(self) -> str | None:
        text = self._buffer
        if self._skip_lf:
            # A CR ended the previous line.  Ignore exactly one immediately
            # following LF, including when it arrives in the next chunk.
            if not text:
                return None
            if text.startswith("\n"):
                text = text[1:]
                self._buffer = text
            self._skip_lf = False
            if not text:
                return None
        for index, character in enumerate(text):
            if character == "\n":
                line = text[:index]
                self._buffer = text[index + 1 :]
                return line
            if character == "\r":
                line = text[:index]
                if index + 1 < len(text):
                    if text[index + 1] == "\n":
                        self._buffer = text[index + 2 :]
                    else:
                        self._buffer = text[index + 1 :]
                else:
                    self._buffer = ""
                    self._skip_lf = True
                return line
        return None

    def _process_line(self, line: str) -> str | None:
        if line == "":
            if self._data:
                event = "\n".join(self._data)
                self._data.clear()
                return event
            return None
        if line.startswith(":"):
            return None
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "data":
            self._data.append(value)
        # event/id/retry are SSE metadata, not Gemini payload.
        return None

    def feed(self, chunk: bytes) -> list[str]:
        if self._closed:
            return []
        text = self._decoder.decode(chunk, final=False)
        if self._first_text:
            if text:
                self._first_text = False
                if text.startswith("\ufeff"):
                    text = text[1:]
        if text:
            self._buffer += text
        events: list[str] = []
        while True:
            line = self._take_line()
            if line is None:
                break
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        return events

    def finish(self) -> None:
        """Close the parser without dispatching a trailing partial event."""

        self._closed = True

    @property
    def has_pending_event(self) -> bool:
        """True when EOF arrived before an event's blank-line delimiter."""

        if self._data:
            return True
        # A complete line without its blank terminator also remains pending.
        return bool(self._buffer)

    @property
    def has_partial_utf8(self) -> bool:
        if self._closed:
            return False
        return bool(self._decoder.getstate()[0])


class DownstreamWriter:
    """Owns the single downstream SSE response and its write lock.

    Content, terminal frames and comments all use one lock.  Heartbeat comments
    are not content and never update the body-progress timestamps.
    """

    def __init__(
        self,
        request: web.Request,
        *,
        model: str,
        rid: str,
        heartbeat_interval: float,
        total_deadline: float | None,
    ) -> None:
        self._request = request
        self._model = model
        self._rid = rid
        self._heartbeat_interval = heartbeat_interval
        self._total_deadline = total_deadline
        self._lock = asyncio.Lock()
        self._started = False
        self._start_attempted = False
        self._finished = False
        self._created = int(time.time())
        self.first_write_at: float | None = None
        self.last_write_at: float | None = None
        self.response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @property
    def started(self) -> bool:
        return self._started

    @property
    def start_attempted(self) -> bool:
        return self._start_attempted

    @property
    def finished(self) -> bool:
        return self._finished

    async def _write(self, payload: bytes) -> None:
        try:
            if self._total_deadline is None:
                await self.response.write(payload)
            else:
                remaining = self._total_deadline - time.monotonic()
                if remaining <= 0:
                    raise DownstreamTimeout()
                try:
                    await asyncio.wait_for(
                        self.response.write(payload), timeout=remaining
                    )
                except TimeoutError as exc:
                    raise DownstreamTimeout() from exc
        except DownstreamTimeout:
            raise
        except (aiohttp.ClientConnectionError, ConnectionError, BrokenPipeError) as exc:
            raise ClientDisconnected() from exc
        self.last_write_at = time.monotonic()
        if self.first_write_at is None:
            self.first_write_at = self.last_write_at

    async def _prepare_locked(self) -> None:
        if self._started:
            return
        self._start_attempted = True
        try:
            if self._total_deadline is None:
                await self.response.prepare(self._request)
            else:
                remaining = self._total_deadline - time.monotonic()
                if remaining <= 0:
                    raise DownstreamTimeout()
                try:
                    await asyncio.wait_for(
                        self.response.prepare(self._request), timeout=remaining
                    )
                except TimeoutError as exc:
                    raise DownstreamTimeout() from exc
        except DownstreamTimeout:
            raise
        except (aiohttp.ClientConnectionError, ConnectionError, BrokenPipeError) as exc:
            raise ClientDisconnected() from exc
        self._started = True

    async def start(self) -> None:
        async with self._lock:
            await self._prepare_locked()

    def _chunk(self, delta: dict[str, Any], finish_reason: str | None) -> bytes:
        payload = {
            "id": f"chatcmpl-{self._rid}",
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        return (
            b"data: "
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            + b"\n\n"
        )

    async def content(self, text: str, *, first: bool = False) -> None:
        if not text:
            return
        delta: dict[str, Any] = {"content": text}
        if first:
            delta = {"role": "assistant", "content": text}
        async with self._lock:
            await self._prepare_locked()
            if self._finished:
                return
            await self._write(self._chunk(delta, None))

    async def finish(self, finish_reason: str) -> None:
        async with self._lock:
            await self._prepare_locked()
            if self._finished:
                return
            await self._write(self._chunk({}, finish_reason))
            await self._write(b"data: [DONE]\n\n")
            self._finished = True

    async def error(self, code: str, *, message: str = "upstream stream failed") -> None:
        async with self._lock:
            await self._prepare_locked()
            if self._finished:
                return
            payload = {
                "error": {
                    "message": message,
                    "type": "upstream_error",
                    "code": code,
                }
            }
            await self._write(
                b"data: "
                + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                + b"\n\n"
            )
            self._finished = True

    async def heartbeat(self) -> None:
        async with self._lock:
            if not self._started or self._finished:
                return
            await self._write(b": keepalive\n\n")

    async def heartbeat_loop(self) -> None:
        while not self._finished:
            await asyncio.sleep(self._heartbeat_interval)
            if self._finished:
                return
            try:
                await self.heartbeat()
            except (ClientDisconnected, DownstreamTimeout):
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                return

    def abort(self) -> None:
        """Force-close the downstream connection after a terminal timeout."""

        self._finished = True
        try:
            transport = self._request.transport
            if transport is not None:
                transport.close()
        except Exception:
            pass
        try:
            self.response.force_close()
        except Exception:
            pass

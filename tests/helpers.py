from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiohttp import web
from aiohttp.test_utils import TestServer

from gemini_bridge.app import BridgeService
from gemini_bridge.config import BridgeConfig, load_config
from gemini_bridge.stream import SSEParser

TEST_TOKEN = "test-local-token"
TEST_KEY = "test-gemini-key"
MODEL = "gemini-3.5-flash-lite"


def base_limits(**overrides: Any) -> dict[str, Any]:
    limits = {
        "max_concurrent_generation": 1,
        "max_queued": 1,
        "queue_wait_seconds": 0.5,
        "connect_header_timeout_seconds": 0.5,
        "first_body_budget_seconds": 1.0,
        "body_idle_timeout_seconds": 0.5,
        "request_total_timeout_seconds": 3.0,
        "auto_retry_503": 0,
        "retry_backoff_min_seconds": 0.01,
        "retry_backoff_max_seconds": 0.02,
        "heartbeat_interval_seconds": 0.1,
    }
    limits.update(overrides)
    return limits


def make_config(
    directory: Path,
    upstream_url: str,
    *,
    limits: dict[str, Any] | None = None,
    proxy_url: str | None = None,
) -> BridgeConfig:
    directory.mkdir(parents=True, exist_ok=True)
    token_file = directory / "local-token"
    key_file = directory / "gemini-key"
    token_file.write_text(TEST_TOKEN, encoding="utf-8")
    key_file.write_text(TEST_KEY, encoding="utf-8")
    config = {
        "server": {
            "host": "127.0.0.1",
            "port": 8791,
            "access_token_file": str(token_file),
            "max_request_bytes": 16 * 1024 * 1024,
        },
        "upstream": {
            "base_url": upstream_url,
            "api_version": "v1beta",
            "api_key_file": str(key_file),
            "proxy_url": proxy_url,
            "models": [MODEL],
        },
        "limits": limits or base_limits(),
        "logging": {
            "file": str(directory / "bridge.jsonl"),
            "max_bytes": 1024 * 1024,
            "backup_count": 2,
        },
    }
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return load_config(config_path)


class MockUpstream:
    def __init__(self, handler: Callable[[web.Request, dict[str, Any], "MockUpstream"], Awaitable[web.StreamResponse]]) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.app = web.Application()
        self.app.router.add_post("/{tail:.*}", self._handle)
        self.server: TestServer | None = None
        self.url = ""

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.calls.append(
            {
                "path": request.path,
                "query": dict(request.query),
                "api_key": request.headers.get("x-goog-api-key"),
                "content_type": request.headers.get("Content-Type"),
                "accept": request.headers.get("Accept"),
                "body": body,
            }
        )
        return await self.handler(request, body, self)

    async def start(self) -> None:
        self.server = TestServer(self.app)
        await self.server.start_server()
        self.url = str(self.server.make_url("")).rstrip("/")

    async def stop(self) -> None:
        if self.server is not None:
            await self.server.close()
            self.server = None


class BridgeHarness:
    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.service = BridgeService(config)
        self.server: TestServer | None = None
        self.url = ""

    async def start(self) -> None:
        self.server = TestServer(self.service.app, handler_cancellation=True)
        await self.server.start_server()
        self.url = str(self.server.make_url("")).rstrip("/")

    async def stop(self) -> None:
        if self.server is not None:
            await self.server.close()
            self.server = None

    def headers(self, token: str = TEST_TOKEN) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    async def read_metrics(self) -> list[dict[str, Any]]:
        path = Path(self.config.logging.file)
        if not path.exists():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        return records


def content_event(text: str, *, finish: str | None = None) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "index": 0,
        "content": {"role": "model", "parts": [{"text": text}]},
    }
    if finish is not None:
        candidate["finishReason"] = finish
    return {"candidates": [candidate]}


def finish_event(reason: str = "STOP") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "index": 0,
                "content": {"role": "model", "parts": []},
                "finishReason": reason,
            }
        ]
    }


def sse_bytes(obj: dict[str, Any] | str) -> bytes:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return b"data: " + text.encode("utf-8") + b"\n\n"


async def read_sse_events(response: Any) -> tuple[list[str], bytes]:
    parser = SSEParser()
    events: list[str] = []
    raw = bytearray()
    async for chunk in response.content.iter_any():
        raw.extend(chunk)
        events.extend(parser.feed(chunk))
    parser.finish()
    return events, bytes(raw)


def openai_chunks(events: list[str]) -> dict[str, Any]:
    text: list[str] = []
    finish_reasons: list[str] = []
    done = 0
    errors: list[dict[str, Any]] = []
    for event in events:
        if event == "[DONE]":
            done += 1
            continue
        data = json.loads(event)
        if "error" in data:
            errors.append(data["error"])
            continue
        for choice in data.get("choices", []):
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                text.append(delta["content"])
            if choice.get("finish_reason") is not None:
                finish_reasons.append(choice["finish_reason"])
    return {
        "text": "".join(text),
        "finish_reasons": finish_reasons,
        "done": done,
        "errors": errors,
    }

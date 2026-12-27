from __future__ import annotations

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import tempfile
import time
import unittest
from typing import Any, Callable, Awaitable

import aiohttp
from aiohttp import web

from gemini_bridge.app import BridgeService
from gemini_bridge.config import BridgeConfig
from tests.helpers import (
    MODEL,
    TEST_TOKEN,
    BridgeHarness,
    MockUpstream,
    base_limits,
    content_event,
    finish_event,
    make_config,
    openai_chunks,
    read_sse_events,
    sse_bytes,
)


def request_body(content: str = "你好", **extra: Any) -> dict[str, Any]:
    value = {
        "model": MODEL,
        "stream": True,
        "messages": [
            {"role": "system", "content": "这是测试系统指令"},
            {"role": "user", "content": content},
        ],
    }
    value.update(extra)
    return value


class IntegrationBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.client = aiohttp.ClientSession()
        self._cleanup: list[Any] = []
        self.counter = 0

    async def asyncTearDown(self) -> None:
        for item in reversed(self._cleanup):
            with suppress(Exception):
                await item.stop()
        await self.client.close()
        self.tmp.cleanup()

    async def start_mock(
        self,
        handler: Callable[[web.Request, dict[str, Any], MockUpstream], Awaitable[web.StreamResponse]],
    ) -> MockUpstream:
        mock = MockUpstream(handler)
        await mock.start()
        self._cleanup.append(mock)
        return mock

    async def start_bridge(
        self,
        upstream_url: str,
        *,
        limits: dict[str, Any] | None = None,
    ) -> BridgeHarness:
        self.counter += 1
        cfg_dir = self.dir / f"cfg-{self.counter}"
        config = make_config(cfg_dir, upstream_url, limits=limits or base_limits())
        harness = BridgeHarness(config)
        await harness.start()
        self._cleanup.append(harness)
        return harness

    def chat_url(self, harness: BridgeHarness) -> str:
        return harness.url + "/v1/chat/completions"

    async def post_chat(
        self,
        harness: BridgeHarness,
        body: dict[str, Any],
        *,
        token: str = TEST_TOKEN,
        timeout: float = 10.0,
    ) -> tuple[int, str, bytes]:
        async with self.client.post(
            self.chat_url(harness),
            json=body,
            headers=harness.headers(token),
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            raw = await response.read()
            return response.status, response.headers.get("Content-Type", ""), raw

    async def post_sse(
        self,
        harness: BridgeHarness,
        body: dict[str, Any],
        *,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, Any], list[str]]:
        async with self.client.post(
            self.chat_url(harness),
            json=body,
            headers=harness.headers(),
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            events, _raw = await read_sse_events(response)
            return response.status, openai_chunks(events), events

    async def health(self, harness: BridgeHarness) -> dict[str, Any]:
        async with self.client.get(harness.url + "/health") as response:
            return await response.json()


class SuccessIntegrationTests(IntegrationBase):
    async def test_fourteen_system_example_markers_and_single_upstream_call(self):
        labels = {
            8: "example_user",
            9: "example_assistant",
            11: "example_user",
            12: "example_assistant",
        }
        systems = []
        for index in range(14):
            message = {"role": "system", "content": f"system-{index}"}
            if index in labels:
                message["name"] = labels[index]
            systems.append(message)
        systems[10]["content"] = "保留第10段\n原样"
        systems[13]["content"] = "  保留第13段  "
        messages = systems + [
            {"role": "assistant", "content": "真实回复"},
            {"role": "user", "content": "真实输入"},
        ]
        request = {
            "model": MODEL,
            "stream": True,
            "frequency_penalty": 0,
            "max_tokens": 2048,
            "presence_penalty": 0,
            "temperature": 1,
            "top_p": 1,
            "messages": messages,
        }
        upstream_body: dict[str, Any] = {}

        async def handler(request: web.Request, body: dict[str, Any], mock: MockUpstream):
            upstream_body.update(body)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("探针实机回复")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, result, _events = await self.post_sse(harness, request)

        self.assertEqual(status, 200)
        self.assertEqual(len(mock.calls), 1)
        self.assertEqual(result["text"], "探针实机回复")
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(result["done"], 1)
        self.assertEqual(result["errors"], [])

        labels_by_index = {
            8: "[示例输入]",
            9: "[示例回复]",
            11: "[示例输入]",
            12: "[示例回复]",
        }
        expected_parts = []
        for index, message in enumerate(systems):
            label = labels_by_index.get(index)
            expected_parts.append(
                f"{label}\n{message['content']}" if label else message["content"]
            )
        self.assertEqual(
            upstream_body["systemInstruction"],
            {"parts": [{"text": "\n\n".join(expected_parts)}]},
        )
        self.assertEqual(
            upstream_body["contents"],
            [
                {"role": "model", "parts": [{"text": "真实回复"}]},
                {"role": "user", "parts": [{"text": "真实输入"}]},
            ],
        )
        self.assertEqual(len(upstream_body["contents"]), 2)

    async def test_streaming_incremental_chinese_split_and_passthrough(self):
        release = asyncio.Event()
        first_sent = asyncio.Event()
        upstream_body: dict[str, Any] = {}

        async def handler(request: web.Request, body: dict[str, Any], mock: MockUpstream):
            upstream_body.update(body)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            first = sse_bytes(content_event("第一段正文"))
            # Split both a Chinese UTF-8 character and the SSE frame.
            await response.write(first[:12])
            await asyncio.sleep(0.01)
            await response.write(first[12:])
            first_sent.set()
            await release.wait()
            await response.write(sse_bytes(content_event("第二段正文", finish="STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        response = await self.client.post(
            self.chat_url(harness),
            json=request_body(),
            headers=harness.headers(),
        )
        self.assertEqual(response.status, 200)
        parser_events: list[str] = []
        from gemini_bridge.stream import SSEParser

        parser = SSEParser()
        iterator = response.content.iter_any().__aiter__()
        saw_first = False
        while True:
            try:
                chunk = await asyncio.wait_for(anext(iterator), timeout=2)
            except StopAsyncIteration:
                break
            events = parser.feed(chunk)
            parser_events.extend(events)
            if any("第一段正文" in event for event in events):
                saw_first = True
                break
        self.assertTrue(saw_first, "first content must be forwarded before upstream finish")
        self.assertFalse(release.is_set())
        release.set()
        remaining, _raw = await read_sse_events_from_iterator(iterator, parser)
        all_events = parser_events + remaining
        response.release()
        result = openai_chunks(all_events)
        self.assertEqual(result["text"], "第一段正文第二段正文")
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(result["done"], 1)
        self.assertEqual(result["errors"], [])

        self.assertEqual(len(mock.calls), 1)
        call = mock.calls[0]
        self.assertEqual(
            call["path"],
            "/v1beta/models/" + MODEL + ":streamGenerateContent",
        )
        self.assertEqual(call["query"], {"alt": "sse"})
        self.assertEqual(call["api_key"], "test-gemini-key")
        self.assertEqual(call["content_type"], "application/json")
        self.assertEqual(call["accept"], "text/event-stream")
        self.assertEqual(
            upstream_body["systemInstruction"],
            {"parts": [{"text": "这是测试系统指令"}]},
        )
        self.assertEqual(
            upstream_body["contents"],
            [{"role": "user", "parts": [{"text": "你好"}]}],
        )

        metrics = await harness.read_metrics()
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(summary["outcome"], "ok")
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["chars"], len("第一段正文第二段正文"))
        self.assertEqual(summary["finish_reason"], "stop")
        self.assertEqual(summary["classification"], "normal")
        self.assertIn("header_ms", summary)
        self.assertIn("first_body_ms", summary)
        self.assertIn("first_write_ms", summary)
        serialized = json.dumps(metrics, ensure_ascii=False)
        self.assertNotIn("你好", serialized)
        self.assertNotIn("test-gemini-key", serialized)
        self.assertNotIn("test-local-token", serialized)
        self.assertNotIn("systemInstruction", serialized)

    async def test_finish_length_and_empty_are_classified(self):
        async def handler(request: web.Request, body: dict[str, Any], mock: MockUpstream):
            call = len(mock.calls)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if call == 1:
                await response.write(sse_bytes(content_event("截断正文", finish="MAX_TOKENS")))
            elif call == 2:
                await response.write(sse_bytes(finish_event("STOP")))
            else:
                await response.write(
                    sse_bytes(content_event("代码块\n```\n未闭合", finish="STOP"))
                )
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status1, result1, _ = await self.post_sse(harness, request_body("长度"))
        self.assertEqual(status1, 200)
        self.assertEqual(result1["text"], "截断正文")
        self.assertEqual(result1["finish_reasons"], ["length"])
        self.assertEqual(result1["done"], 1)
        status2, result2, _ = await self.post_sse(harness, request_body("空"))
        self.assertEqual(status2, 200)
        self.assertEqual(result2["text"], "")
        self.assertEqual(result2["finish_reasons"], ["stop"])
        self.assertEqual(result2["done"], 1)
        status3, result3, _ = await self.post_sse(harness, request_body("围栏"))
        self.assertEqual(status3, 200)
        self.assertEqual(result3["text"], "代码块\n```\n未闭合")
        self.assertEqual(result3["finish_reasons"], ["stop"])
        metrics = await harness.read_metrics()
        summaries = [m for m in metrics if m["event"] == "request"]
        self.assertEqual(len(summaries), 3)
        self.assertTrue(summaries[1]["empty"])

    async def test_same_content_twice_is_two_requests(self):
        async def handler(request: web.Request, body: dict[str, Any], mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("重复也要各自处理")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        first_status, first, _ = await self.post_sse(harness, request_body("同样内容"))
        second_status, second, _ = await self.post_sse(harness, request_body("同样内容"))
        self.assertEqual((first_status, second_status), (200, 200))
        self.assertEqual(first["text"], second["text"])
        self.assertEqual(len(mock.calls), 2)


class PassthroughIntegrationTests(IntegrationBase):
    async def test_same_package_multi_event_comments_and_exact_text(self):
        exact = "第一行\n```\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n【景】图书馆·第1日·夜晚\n```\n【阶段存档·增量】\n库存：无变化\n未闭合围栏```"
        async def handler(request: web.Request, body: dict[str, Any], mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(
                b": upstream keepalive\n\n"
                + sse_bytes(content_event("第一行\n```\n"))
                + sse_bytes(content_event("【状态·甲】疼痛 无｜服从 无｜恐惧 无\n"))
            )
            await response.write(
                sse_bytes(content_event("【景】图书馆·第1日·夜晚\n```\n【阶段存档·增量】\n库存：无变化\n未闭合围栏```", finish="STOP"))
            )
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, result, _ = await self.post_sse(harness, request_body(exact))
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], exact)
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(result["done"], 1)


async def read_sse_events_from_iterator(iterator, parser) -> tuple[list[str], bytes]:
    events: list[str] = []
    raw = bytearray()
    while True:
        try:
            chunk = await asyncio.wait_for(anext(iterator), timeout=5)
        except StopAsyncIteration:
            break
        raw.extend(chunk)
        events.extend(parser.feed(chunk))
    parser.finish()
    return events, bytes(raw)


if __name__ == "__main__":
    unittest.main()

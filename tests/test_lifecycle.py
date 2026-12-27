from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import time
import unittest
from unittest import mock

import aiohttp
from aiohttp import web

from gemini_bridge.stream import DownstreamWriter
from tests.helpers import (
    MODEL,
    base_limits,
    content_event,
    finish_event,
    openai_chunks,
    sse_bytes,
)
from tests.test_integration import IntegrationBase, request_body
from tests.helpers import MockUpstream


async def wait_until(predicate, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        result = await predicate()
        if result:
            return result
        await asyncio.sleep(0.02)
    return await predicate()


class LifecycleTests(IntegrationBase):
    async def test_health_models_and_auth(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=500)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        async with self.client.get(harness.url + "/health") as response:
            health = await response.json()
        self.assertTrue(health["ok"])
        self.assertEqual(health["active_generations"], 0)
        self.assertEqual(health["queued_requests"], 0)

        async with self.client.get(
            harness.url + "/v1/models",
            headers={"Authorization": "Bearer wrong"},
        ) as response:
            self.assertEqual(response.status, 401)
        async with self.client.get(
            harness.url + "/v1/models", headers=harness.headers()
        ) as response:
            models = await response.json()
        self.assertEqual([item["id"] for item in models["data"]], [MODEL])

    async def test_concurrency_one_queue_one_and_local_busy(self):
        release_first = asyncio.Event()
        first_received = asyncio.Event()

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            if len(mock.calls) == 1:
                first_received.set()
                await release_first.wait()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("ok")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=5.0,
                first_body_budget_seconds=10.0,
                request_total_timeout_seconds=15.0,
                queue_wait_seconds=2.0,
            ),
        )
        first = asyncio.create_task(self.post_sse(harness, request_body("one")))
        await asyncio.wait_for(first_received.wait(), 2)
        second = asyncio.create_task(self.post_sse(harness, request_body("two")))
        await wait_until(lambda: self._queued(harness, 1))
        status, _ct, raw = await self.post_chat(harness, request_body("three"))
        self.assertEqual(status, 429)
        import json
        self.assertEqual(json.loads(raw)["error"]["code"], "local_busy")
        release_first.set()
        one = await first
        two = await second
        self.assertEqual(one[0], 200)
        self.assertEqual(two[0], 200)
        self.assertEqual(len(mock.calls), 2)
        health = await self.health(harness)
        self.assertEqual(health["active_generations"], 0)
        self.assertEqual(health["queued_requests"], 0)

    async def _queued(self, harness, expected: int) -> bool:
        health = await self.health(harness)
        return health["queued_requests"] == expected

    async def test_cancel_while_waiting_for_headers_releases_gate(self):
        release_first = asyncio.Event()
        first_received = asyncio.Event()

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            if len(mock.calls) == 1:
                first_received.set()
                await release_first.wait()
                return web.Response(status=503)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("第二个请求成功")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=5.0,
                first_body_budget_seconds=10.0,
                request_total_timeout_seconds=15.0,
                queue_wait_seconds=2.0,
            ),
        )
        task = asyncio.create_task(self.post_sse(harness, request_body("cancel-wait")))
        await asyncio.wait_for(first_received.wait(), 2)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        released = await wait_until(lambda: self._idle(harness), timeout=2.0)
        self.assertTrue(released, "gate was not released within 2s")
        status, result, _ = await self.post_sse(harness, request_body("next"))
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "第二个请求成功")
        release_first.set()
        health = await self.health(harness)
        self.assertEqual(health["active_generations"], 0)
        self.assertEqual(health["queued_requests"], 0)

    async def _idle(self, harness) -> bool:
        health = await self.health(harness)
        return health["active_generations"] == 0 and health["queued_requests"] == 0

    async def test_cancel_during_stream_releases_gate(self):
        release_first = asyncio.Event()
        first_received = asyncio.Event()

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            if len(mock.calls) == 1:
                first_received.set()
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(sse_bytes(content_event("流中第一段")))
                await release_first.wait()
                await response.write_eof()
                return response
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("后续成功")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=5.0,
                first_body_budget_seconds=10.0,
                request_total_timeout_seconds=15.0,
                queue_wait_seconds=2.0,
                body_idle_timeout_seconds=5.0,
                heartbeat_interval_seconds=0.05,
            ),
        )
        response = await self.client.post(
            self.chat_url(harness),
            json=request_body("cancel-stream"),
            headers=harness.headers(),
        )
        await asyncio.wait_for(first_received.wait(), 2)
        first_chunk = await asyncio.wait_for(response.content.readany(), 2)
        self.assertIn("流中第一段".encode("utf-8")[0:3], first_chunk)
        response.close()
        await asyncio.sleep(0)
        released = await wait_until(lambda: self._idle(harness), timeout=2.0)
        self.assertTrue(released, "gate was not released after stream cancel")
        metrics = await harness.read_metrics()
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(summary["classification"], "client_cancel")
        self.assertEqual(summary["error_origin"], "client")
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["downstream_http_status"], 200)
        status, result, _ = await self.post_sse(harness, request_body("next"))
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "后续成功")
        release_first.set()
        health = await self.health(harness)
        self.assertEqual(health["active_generations"], 0)
        self.assertEqual(health["queued_requests"], 0)

    async def test_30_sequential_requests_no_leak(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("第" + str(len(mock.calls)) + "轮")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        for index in range(30):
            status, result, _ = await self.post_sse(harness, request_body(str(index)))
            self.assertEqual(status, 200)
            self.assertEqual(result["text"], "第" + str(index + 1) + "轮")
            self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(len(mock.calls), 30)
        health = await self.health(harness)
        self.assertEqual(health["active_generations"], 0)
        self.assertEqual(health["queued_requests"], 0)
        metrics = await harness.read_metrics()
        self.assertEqual(len([m for m in metrics if m["event"] == "request"]), 30)


class QueueTimeoutTests(IntegrationBase):
    async def test_queued_request_times_out_with_local_busy(self):
        release = asyncio.Event()
        first = asyncio.Event()
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            if len(mock.calls) == 1:
                first.set()
                await release.wait()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("done")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=5.0,
                first_body_budget_seconds=10.0,
                request_total_timeout_seconds=15.0,
                queue_wait_seconds=0.1,
            ),
        )
        one = asyncio.create_task(self.post_sse(harness, request_body("one")))
        await asyncio.wait_for(first.wait(), 2)
        status, _ct, raw = await self.post_chat(harness, request_body("queued-timeout"))
        self.assertEqual(status, 429)
        import json
        self.assertEqual(json.loads(raw)["error"]["code"], "local_busy")
        release.set()
        await one


class TotalTimeoutBlockedDownstreamTests(IntegrationBase):
    async def test_total_timeout_covers_blocked_downstream_write(self):
        write_started = asyncio.Event()
        original_init = DownstreamWriter.__init__
        original_write = web.StreamResponse.write
        hooked = {"first": True}

        def slow_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if hooked["first"]:
                hooked["first"] = False

                async def slow_write(data):
                    write_started.set()
                    await asyncio.sleep(5)
                    return await original_write(self.response, data)

                # Only this bridge writer is slow; the mock upstream keeps
                # its normal StreamResponse.write.
                self.response.write = slow_write

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("会被下游阻塞的正文")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock_upstream = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock_upstream.url,
            limits=base_limits(
                connect_header_timeout_seconds=1.0,
                first_body_budget_seconds=3.0,
                body_idle_timeout_seconds=3.0,
                request_total_timeout_seconds=1.0,
                heartbeat_interval_seconds=0.05,
            ),
        )
        task = None
        with mock.patch.object(DownstreamWriter, "__init__", slow_init):
            task = asyncio.create_task(
                self.client.post(
                    self.chat_url(harness),
                    json=request_body("blocked-write"),
                    headers=harness.headers(),
                    timeout=aiohttp.ClientTimeout(total=10),
                )
            )
            await asyncio.wait_for(write_started.wait(), 2.0)
            released = await wait_until(lambda: self._idle(harness), timeout=2.0)
            self.assertTrue(released, "execution gate was not released after total timeout")
            if task.done():
                with suppress(Exception):
                    task.result().close()
            else:
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            await asyncio.sleep(0.05)
            metrics = await harness.read_metrics()
            summary = [m for m in metrics if m["event"] == "request"][-1]
            self.assertEqual(summary["error_code"], "request_total_timeout")
            self.assertEqual(summary["outcome"], "error")
            self.assertTrue(summary["committed"])

        # The slot must be usable again after the timed-out request.
        status, result, _ = await self.post_sse(harness, request_body("after-timeout"))
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "会被下游阻塞的正文")

    async def _idle(self, harness) -> bool:
        health = await self.health(harness)
        return health["active_generations"] == 0 and health["queued_requests"] == 0


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import asyncio
import json
import unittest

from aiohttp import web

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


class FailureIntegrationTests(IntegrationBase):
    async def test_header_timeout_reason_is_selected_once(self):
        cases = [
            ("header", 0.2, 0.35, 2.4, "header_timeout"),
            ("first body", 2.0, 0.2, 2.4, "first_body_timeout"),
            ("total", 2.0, 2.4, 0.2, "request_total_timeout"),
        ]
        for label, header, first, total, expected in cases:
            with self.subTest(label=label):
                async def handler(
                    request: web.Request, body: dict, mock: MockUpstream
                ):
                    await asyncio.sleep(0.5)
                    return web.Response(status=200)

                mock = await self.start_mock(handler)
                harness = await self.start_bridge(
                    mock.url,
                    limits=base_limits(
                        connect_header_timeout_seconds=header,
                        first_body_budget_seconds=first,
                        request_total_timeout_seconds=total,
                    ),
                )
                status, _ct, raw = await self.post_chat(harness, request_body())
                self.assertEqual(status, 504)
                self.assertEqual(json.loads(raw)["error"]["code"], expected)
                self.assertEqual(len(mock.calls), 1)

    async def test_invalid_role_returns_400_and_logs_shape(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=500)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        for role in ([], {}):
            with self.subTest(role=type(role).__name__):
                status, _ct, raw = await self.post_chat(
                    harness,
                    request_body(messages=[{"role": role, "content": "synthetic"}]),
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(raw)["error"]["code"], "unsupported_role"
                )
        self.assertEqual(len(mock.calls), 0)
        metrics = await harness.read_metrics()
        shapes = [m for m in metrics if m["event"] == "request_shape"]
        self.assertEqual([m["error_code"] for m in shapes], ["unsupported_role"] * 2)

    async def test_upstream_http_status_is_not_replaced_by_error_code(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            error = sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}})
            if call == 1:
                return web.Response(status=503)
            if call == 2:
                return web.Response(
                    body=error, content_type="text/event-stream"
                )
            if call == 3:
                return web.Response(
                    body=sse_bytes(content_event("已出字")) + error,
                    content_type="text/event-stream",
                )
            return web.Response(
                body=b": no text\n\n", content_type="text/event-stream"
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(
            (status, json.loads(raw)["error"]["code"]), (503, "upstream_503")
        )
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(
            (status, json.loads(raw)["error"]["code"]), (503, "upstream_503")
        )
        status, result, _events = await self.post_sse(harness, request_body())
        self.assertEqual((status, result["text"], result["done"]), (200, "已出字", 0))
        self.assertEqual(result["finish_reasons"], [])
        self.assertEqual(result["errors"][-1]["code"], "upstream_503")
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(
            (status, json.loads(raw)["error"]["code"]), (502, "upstream_eof")
        )
        await asyncio.sleep(0.02)
        rows = await harness.read_metrics()
        self.assertEqual(len(mock.calls), 4)
        for event in ("attempt", "request"):
            records = [r for r in rows if r["event"] == event]
            with self.subTest(event=event):
                self.assertEqual(
                    [r["error_code"] for r in records],
                    ["upstream_503", "upstream_503", "upstream_503", "upstream_eof"],
                )
                self.assertEqual(
                    [r["upstream_http_status"] for r in records],
                    [503, 200, 200, 200],
                )

    async def test_cr_terminated_finish_and_partial_event(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            head = sse_bytes(content_event("已收到"))
            tail = sse_bytes(finish_event("STOP")).rstrip(b"\n")
            terminator = b"\r" if len(mock.calls) == 1 else b"\r\r"
            return web.Response(
                body=head + tail + terminator,
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, result, _events = await self.post_sse(harness, request_body())
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "已收到")
        self.assertEqual(result["done"], 0)
        self.assertEqual(result["errors"][0]["code"], "upstream_eof_partial_event")
        status, result, _events = await self.post_sse(harness, request_body())
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "已收到")
        self.assertEqual(result["done"], 1)
        self.assertEqual(result["finish_reasons"], ["stop"])

    async def test_example_name_diagnostics_and_validation_order(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=500)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)

        # Valid example marker mixed with an unknown field: the legal name
        # must not be reported as an unsupported field.
        valid_mixed = request_body()
        valid_mixed["messages"] = [
            {
                "role": "system",
                "content": "SECRET_SYSTEM_VALID_MIXED",
                "name": "example_user",
                "tool_calls": [],
            },
            {"role": "user", "content": "SECRET_USER_VALID_MIXED"},
        ]
        status, _content_type, _raw = await self.post_chat(harness, valid_mixed)
        self.assertEqual(status, 400)
        self.assertEqual(len(mock.calls), 0)
        metrics = await harness.read_metrics()
        shape = [m for m in metrics if m["event"] == "request_shape"][-1]
        self.assertEqual(shape["error_code"], "unsupported_message_field")
        self.assertEqual(
            shape["shape"]["unsupported_message_fields"],
            [{"index": 0, "fields": ["tool_calls"]}],
        )
        serialized = json.dumps(metrics, ensure_ascii=False)
        self.assertNotIn("SECRET_SYSTEM_VALID_MIXED", serialized)
        self.assertNotIn("SECRET_USER_VALID_MIXED", serialized)

        # Exact case/whitespace matching and non-string names are local 400s;
        # only field names are logged, values are never persisted.
        invalid_name = request_body()
        invalid_name["messages"] = [
            {
                "role": "system",
                "content": "SECRET_SYSTEM_INVALID_NAME",
                "name": "Example_User",
                "tool_calls": [],
            },
            {"role": "user", "content": "SECRET_USER_INVALID_NAME"},
        ]
        status, _content_type, _raw = await self.post_chat(harness, invalid_name)
        self.assertEqual(status, 400)
        self.assertEqual(len(mock.calls), 0)
        metrics = await harness.read_metrics()
        shape = [m for m in metrics if m["event"] == "request_shape"][-1]
        self.assertEqual(shape["error_code"], "unsupported_message_name")
        self.assertEqual(
            shape["shape"]["unsupported_message_fields"],
            [{"index": 0, "fields": ["name", "tool_calls"]}],
        )
        serialized = json.dumps(metrics, ensure_ascii=False)
        self.assertNotIn("SECRET_SYSTEM_INVALID_NAME", serialized)
        self.assertNotIn("SECRET_USER_INVALID_NAME", serialized)
        self.assertNotIn("Example_User", serialized)

    async def test_unsupported_message_field_logs_sanitized_shape(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=500)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        body = request_body()
        body["messages"][1]["name"] = "secret-name"
        status, _content_type, _raw = await self.post_chat(harness, body)
        self.assertEqual(status, 400)
        self.assertEqual(len(mock.calls), 0)
        metrics = await harness.read_metrics()
        shapes = [m for m in metrics if m["event"] == "request_shape"]
        self.assertEqual(len(shapes), 1)
        shape = shapes[-1]
        self.assertEqual(shape["error_code"], "unsupported_message_field")
        self.assertEqual(
            shape["shape"]["unsupported_message_fields"],
            [{"index": 1, "fields": ["name"]}],
        )
        self.assertEqual(
            shape["shape"]["messages"][1]["fields"], ["content", "name", "role"]
        )
        serialized = json.dumps(metrics, ensure_ascii=False)
        self.assertNotIn("secret-name", serialized)
        self.assertNotIn("这是测试系统指令", serialized)
        self.assertNotIn("你好", serialized)

    async def test_503_retry_enabled_then_success(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            if len(mock.calls) == 1:
                return web.Response(status=503, headers={"Retry-After": "0"})
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("重试后成功")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url, limits=base_limits(auto_retry_503=1)
        )
        status, result, _ = await self.post_sse(harness, request_body())
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "重试后成功")
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(len(mock.calls), 2)
        metrics = await harness.read_metrics()
        attempts = [m for m in metrics if m["event"] == "attempt"]
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(len(attempts), 2)
        self.assertEqual(summary["attempts"], 2)
        self.assertEqual(summary["outcome"], "ok")

    async def test_503_default_no_retry(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=503)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, _ct, raw = await self.post_chat(harness, request_body())
        body = json.loads(raw)
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "upstream_503")
        self.assertEqual(len(mock.calls), 1)
        metrics = await harness.read_metrics()
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["outcome"], "error")
        self.assertEqual(summary["classification"], "upstream_503")

    async def test_continuous_503_with_one_retry(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=503)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url, limits=base_limits(auto_retry_503=1)
        )
        status, _ct, raw = await self.post_chat(harness, request_body())
        body = json.loads(raw)
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "upstream_503")
        self.assertEqual(len(mock.calls), 2)

    async def test_429_no_retry(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(status=429)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url, limits=base_limits(auto_retry_503=1)
        )
        status, _ct, raw = await self.post_chat(harness, request_body())
        body = json.loads(raw)
        self.assertEqual(status, 429)
        self.assertEqual(body["error"]["code"], "upstream_429")
        self.assertEqual(len(mock.calls), 1)

    async def test_header_timeout_is_classified(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            await asyncio.sleep(0.3)
            return web.Response(status=200)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=0.1,
                first_body_budget_seconds=1.0,
                request_total_timeout_seconds=2.0,
            ),
        )
        status, _ct, raw = await self.post_chat(harness, request_body())
        body = json.loads(raw)
        self.assertEqual(status, 504)
        self.assertEqual(body["error"]["code"], "header_timeout")
        self.assertEqual(len(mock.calls), 1)

    async def test_first_body_timeout_with_only_heartbeats(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            try:
                for _ in range(30):
                    await response.write(b": keepalive\n\n")
                    await asyncio.sleep(0.02)
            except (ConnectionError, asyncio.CancelledError):
                pass
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=0.5,
                first_body_budget_seconds=0.2,
                body_idle_timeout_seconds=0.5,
                request_total_timeout_seconds=2.0,
            ),
        )
        status, _ct, raw = await self.post_chat(harness, request_body())
        body = json.loads(raw)
        self.assertEqual(status, 504)
        self.assertEqual(body["error"]["code"], "first_body_timeout")
        self.assertEqual(len(mock.calls), 1)
        metrics = await harness.read_metrics()
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(summary["classification"], "local_timeout")

    async def test_body_idle_after_content(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            try:
                await response.write(sse_bytes(content_event("先输出一段")))
                for _ in range(30):
                    await response.write(b": keepalive\n\n")
                    await asyncio.sleep(0.02)
            except (ConnectionError, asyncio.CancelledError):
                pass
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=0.5,
                first_body_budget_seconds=1.0,
                body_idle_timeout_seconds=0.2,
                request_total_timeout_seconds=3.0,
                heartbeat_interval_seconds=0.05,
            ),
        )
        status, result, events = await self.post_sse(harness, request_body())
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "先输出一段")
        self.assertEqual(result["finish_reasons"], [])
        self.assertEqual(result["done"], 0)
        self.assertEqual(result["errors"][-1]["code"], "upstream_body_idle")
        metrics = await harness.read_metrics()
        summary = [m for m in metrics if m["event"] == "request"][-1]
        self.assertEqual(summary["outcome"], "error")
        self.assertTrue(summary["committed"])

    async def test_eof_after_content_and_partial_event(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("部分正文")))
            if call == 2:
                await response.write(b'data: {"candidates": [')
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status1, result1, _ = await self.post_sse(harness, request_body("a"))
        status2, result2, _ = await self.post_sse(harness, request_body("b"))
        self.assertEqual((status1, status2), (200, 200))
        self.assertEqual(result1["text"], "部分正文")
        self.assertEqual(result1["finish_reasons"], [])
        self.assertEqual(result1["done"], 0)
        self.assertEqual(result1["errors"][-1]["code"], "upstream_eof")
        self.assertEqual(result2["text"], "部分正文")
        self.assertEqual(result2["errors"][-1]["code"], "upstream_eof_partial_event")
        self.assertEqual(len(mock.calls), 2)
        metrics = await harness.read_metrics()
        summaries = [m for m in metrics if m["event"] == "request"]
        self.assertEqual([m["classification"] for m in summaries], ["upstream_eof", "upstream_eof"])

    async def test_inband_error_event_before_and_after_content(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if call == 1:
                await response.write(
                    sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}})
                )
            else:
                await response.write(sse_bytes(content_event("已出字")))
                await response.write(
                    sse_bytes({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
                )
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status1, _ct1, raw1 = await self.post_chat(harness, request_body("pre"))
        self.assertEqual(status1, 503)
        self.assertEqual(json.loads(raw1)["error"]["code"], "upstream_503")
        status2, result2, _ = await self.post_sse(harness, request_body("post"))
        self.assertEqual(status2, 200)
        self.assertEqual(result2["text"], "已出字")
        self.assertEqual(result2["finish_reasons"], [])
        self.assertEqual(result2["done"], 0)
        self.assertEqual(result2["errors"][-1]["code"], "upstream_429")
        self.assertEqual(len(mock.calls), 2)


if __name__ == "__main__":
    unittest.main()

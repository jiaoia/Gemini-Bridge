from __future__ import annotations

import json
import unittest
from unittest import mock as unittest_mock

from aiohttp import web

from gemini_bridge.adapter import parse_gemini_event
from gemini_bridge.metrics import Metrics
from gemini_bridge.stage import StageObserver
from tests.helpers import (
    MockUpstream,
    content_event,
    finish_event,
    sse_bytes,
)
from tests.test_integration import IntegrationBase, request_body


class AdapterDiagnosticsTests(unittest.TestCase):
    def test_numeric_503_and_unavailable_only_are_distinguishable(self):
        explicit = parse_gemini_event(
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "private"}}
        )[0]
        self.assertEqual(explicit.error_code, "upstream_503")
        self.assertEqual(explicit.error_origin, "sse")
        self.assertEqual(explicit.sse_error_code, 503)
        self.assertEqual(explicit.sse_error_status, "UNAVAILABLE")
        self.assertNotIn("private", repr(explicit.__dict__))

        mapped = parse_gemini_event({"error": {"status": "UNAVAILABLE"}})[0]
        self.assertEqual(mapped.error_code, "upstream_503")
        self.assertIsNone(mapped.sse_error_code)
        self.assertEqual(mapped.sse_error_status, "UNAVAILABLE")

        unknown = parse_gemini_event({"error": {"status": "MADE_UP"}})[0]
        self.assertEqual(unknown.sse_error_status, "OTHER")
        self.assertEqual(unknown.error_code, "upstream_502")

    def test_native_finish_prompt_block_and_other_values(self):
        start = parse_gemini_event({"candidates": [{"finishReason": "STOP"}]})[0]
        self.assertEqual((start.kind, start.finish_reason, start.native_finish), ("finish", "stop", "STOP"))
        max_tokens = parse_gemini_event({"candidates": [{"finishReason": "MAX_TOKENS"}]})[0]
        self.assertEqual((max_tokens.finish_reason, max_tokens.native_finish), ("length", "MAX_TOKENS"))
        safety = parse_gemini_event({"candidates": [{"finishReason": "SAFETY"}]})[0]
        self.assertEqual((safety.finish_reason, safety.native_finish), ("content_filter", "SAFETY"))
        unknown = parse_gemini_event({"candidates": [{"finishReason": "NEW_KIND"}]})[0]
        self.assertEqual((unknown.finish_reason, unknown.native_finish), ("other", "OTHER"))
        block = parse_gemini_event({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})[0]
        self.assertEqual((block.finish_reason, block.native_finish, block.prompt_block), ("content_filter", None, "PROHIBITED_CONTENT"))
        unknown_block = parse_gemini_event({"promptFeedback": {"blockReason": "MADE_UP"}})[0]
        self.assertEqual(unknown_block.prompt_block, "OTHER")

    def test_same_frame_error_wins_but_native_finish_is_recorded(self):
        events = parse_gemini_event(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "must not be forwarded"}]},
                        "finishReason": "STOP",
                    }
                ],
                "error": {"code": 503, "status": "UNAVAILABLE"},
            }
        )
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.kind, "error")
        self.assertEqual(event.error_code, "upstream_503")
        self.assertEqual(event.native_finish, "STOP")
        self.assertIsNone(event.finish_reason)

    def test_detail_types_are_known_unique_and_bounded(self):
        event = parse_gemini_event(
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "details": [
                        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SECRET"},
                        {"@type": "type.googleapis.com/google.rpc.RetryInfo"},
                        {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
                        {"@type": "type.googleapis.com/google.rpc.ErrorInfo"},
                        {"@type": "type.googleapis.com/google.rpc.BadRequest"},
                        {"@type": "type.googleapis.com/google.rpc.DebugInfo"},
                    ],
                }
            }
        )[0]
        self.assertEqual(event.detail_types, ("ErrorInfo", "RetryInfo", "QuotaFailure", "BadRequest"))
        self.assertNotIn("SECRET", repr(event.__dict__))


class DiagnosticsIntegrationTests(IntegrationBase):
    async def test_request_carries_run_id_started_at_and_version(self):
        from datetime import datetime

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        health = await self.health(harness)
        await self.post_sse(harness, request_body())
        summary = await self._last_request(harness)
        self.assertEqual(summary["run_id"], health["run_id"])
        self.assertEqual(summary["version"], "1.0.0-alpha.10")
        started_at = datetime.fromisoformat(summary["started_at"])
        self.assertIsNotNone(started_at.tzinfo)

    async def _last_request(self, harness):
        metrics = await harness.read_metrics()
        return [row for row in metrics if row["event"] == "request"][-1]

    async def test_direct_http_vs_in_stream_503_origins(self):
        error = sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}})
        mapped_error = sse_bytes({"error": {"status": "UNAVAILABLE"}})

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            if call == 1:
                return web.Response(status=503)
            if call == 2:
                return web.Response(body=mapped_error, content_type="text/event-stream")
            if call == 3:
                return web.Response(
                    body=sse_bytes(content_event("已出字")) + error,
                    content_type="text/event-stream",
                )
            return web.Response(status=500)

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(raw)["error"]["code"], "upstream_503")
        first = await self._last_request(harness)
        self.assertEqual(first["error_origin"], "http")
        self.assertEqual(first["upstream_http_status"], 503)
        self.assertIsNone(first["sse_error_code"])
        self.assertFalse(first["committed"])
        self.assertEqual(first["last_stage"], "NO_TEXT")

        status, _ct, _raw = await self.post_chat(harness, request_body())
        self.assertEqual(status, 503)
        second = await self._last_request(harness)
        self.assertEqual(second["error_origin"], "sse")
        self.assertEqual(second["upstream_http_status"], 200)
        self.assertIsNone(second["sse_error_code"])
        self.assertEqual(second["sse_error_status"], "UNAVAILABLE")
        self.assertEqual(second["error_code"], "upstream_503")
        self.assertFalse(second["committed"])
        self.assertEqual(second["last_stage"], "NO_TEXT")

        status, result, _ = await self.post_sse(harness, request_body())
        self.assertEqual((status, result["text"], result["done"]), (200, "已出字", 0))
        third = await self._last_request(harness)
        self.assertEqual(third["error_origin"], "sse")
        self.assertEqual(third["upstream_http_status"], 200)
        self.assertEqual(third["sse_error_code"], 503)
        self.assertEqual(third["sse_error_status"], "UNAVAILABLE")
        self.assertEqual(third["error_code"], "upstream_503")
        self.assertTrue(third["committed"])
        self.assertEqual(third["last_stage"], "BODY")
        self.assertEqual(len(mock.calls), 3)

    async def test_same_frame_error_beats_finish(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            data = {
                "candidates": [{"finishReason": "STOP"}],
                "error": {"code": 503, "status": "UNAVAILABLE"},
            }
            return web.Response(
                body=sse_bytes(data),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(raw)["error"]["code"], "upstream_503")
        summary = await self._last_request(harness)
        self.assertEqual(summary["error_code"], "upstream_503")
        self.assertEqual(summary["native_finish"], "STOP")
        self.assertIsNone(summary["finish_reason"])
        self.assertEqual(summary["outcome"], "error")
        self.assertFalse(summary["committed"])

    async def test_finish_and_prompt_block_diagnostics(self):
        bodies = [
            sse_bytes(content_event("ok", finish="STOP")),
            sse_bytes(content_event("cut", finish="MAX_TOKENS")),
            sse_bytes(content_event("blocked", finish="SAFETY")),
            sse_bytes({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}),
        ]

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            index = len(mock.calls) - 1
            return web.Response(
                body=bodies[index], content_type="text/event-stream"
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        for _ in range(4):
            status, _result, _events = await self.post_sse(harness, request_body())
            self.assertEqual(status, 200)
        metrics = await harness.read_metrics()
        summaries = [row for row in metrics if row["event"] == "request"]
        self.assertEqual([row["finish_reason"] for row in summaries], ["stop", "length", "content_filter", "content_filter"])
        self.assertEqual([row["native_finish"] for row in summaries], ["STOP", "MAX_TOKENS", "SAFETY", None])
        self.assertEqual([row["prompt_block"] for row in summaries], [None, None, None, "PROHIBITED_CONTENT"])
        self.assertEqual(len(mock.calls), 4)

    async def test_stream_error_stages_after_text(self):
        error = sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}})
        texts = [
            "普通正文",
            "【状态·苏瑶】",
            "【状态·苏瑶】\n身:伤",
            "【景】",
            "【景】大厅",
        ]
        stages = ["BODY", "NPC_HEADER", "NPC_BODY", "SCENE_HEADER", "SCENE_BODY"]

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            return web.Response(
                body=sse_bytes(content_event(texts[call - 1])) + error,
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        results = []
        for text in texts:
            status, result, _ = await self.post_sse(harness, request_body())
            self.assertEqual(status, 200)
            self.assertEqual(result["text"], text)
            self.assertEqual(result["done"], 0)
            results.append(result)
        rows = [row for row in await harness.read_metrics() if row["event"] == "request"]
        self.assertEqual([row["last_stage"] for row in rows], stages)
        self.assertEqual([row["written_chars"] for row in rows], [len(text) for text in texts])
        self.assertEqual([row["body_chars"] for row in rows], [4, 0, 0, 0, 0])
        self.assertEqual([row["body_count_quality"] for row in rows], ["estimated", "exact", "exact", "exact", "exact"])
        self.assertEqual([row["seen_npc"] for row in rows], [False, True, True, False, False])
        self.assertEqual([row["seen_scene"] for row in rows], [False, False, False, True, True])
        self.assertTrue(all(row["committed"] for row in rows))
        self.assertTrue(all(row["error_origin"] == "sse" for row in rows))
        self.assertTrue(all(row["upstream_http_status"] == 200 for row in rows))
        self.assertTrue(all(row["sse_error_code"] == 503 for row in rows))
        self.assertEqual(len(mock.calls), 5)

    async def test_stage_observer_exception_does_not_change_output(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("正文保留")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        with unittest_mock.patch.object(StageObserver, "feed", side_effect=RuntimeError("boom")):
            status, result, _ = await self.post_sse(harness, request_body())
        self.assertEqual((status, result["text"], result["done"]), (200, "正文保留", 1))
        summary = await self._last_request(harness)
        self.assertEqual(summary["last_stage"], "UNKNOWN")
        self.assertEqual(len(mock.calls), 1)
        health = await self.health(harness)
        self.assertEqual((health["active_generations"], health["queued_requests"]), (0, 0))

    async def test_metrics_write_failure_does_not_change_output(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("代理照常返回")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        with unittest_mock.patch.object(Metrics, "attempt", side_effect=OSError("disk full")), unittest_mock.patch.object(
            Metrics, "request", side_effect=OSError("disk full")
        ):
            status, result, _ = await self.post_sse(harness, request_body())
        self.assertEqual((status, result["text"], result["done"]), (200, "代理照常返回", 1))
        self.assertEqual(len(mock.calls), 1)
        health = await self.health(harness)
        self.assertEqual((health["active_generations"], health["queued_requests"]), (0, 0))

    async def test_sentinel_content_and_error_messages_not_logged(self):
        sentinel_user = "SENTINEL_USER_CONTENT_123"
        sentinel_error = "SENTINEL_ERROR_MESSAGE_456"
        sentinel_detail = "SENTINEL_DETAIL_789"
        sentinel_type = "SENTINEL_TYPE_000"
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(
                    {
                        "error": {
                            "code": 503,
                            "status": "UNAVAILABLE",
                            "message": sentinel_error,
                            "details": [
                                {"@type": f"type.googleapis.com/{sentinel_type}", "value": sentinel_detail}
                            ],
                        }
                    }
                ),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        await self.post_chat(harness, request_body(sentinel_user))
        serialized = json.dumps(await harness.read_metrics(), ensure_ascii=False)
        for sentinel in (sentinel_user, sentinel_error, sentinel_detail, sentinel_type):
            self.assertNotIn(sentinel, serialized)


if __name__ == "__main__":
    unittest.main()

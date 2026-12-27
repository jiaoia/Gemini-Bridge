from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock as unittest_mock

import aiohttp
from aiohttp import web

from gemini_bridge.adapter import build_gemini_request
from gemini_bridge.app import BridgeService
from gemini_bridge.config import ConfigError, PerformanceConfig, RoleplayConfig, load_config
from gemini_bridge.metrics import _safe_extra
from gemini_bridge.roleplay import IMMERSIVE_PROMPT
from gemini_bridge.session import AttemptState
from gemini_bridge.stage import StageObserver
from tests.helpers import (
    MODEL,
    TEST_KEY,
    TEST_TOKEN,
    BridgeHarness,
    MockUpstream,
    base_limits,
    content_event,
    finish_event,
    make_config,
    openai_chunks,
    sse_bytes,
)
from tests.test_integration import IntegrationBase, request_body

ROOT = Path(__file__).resolve().parents[1]


class Alpha8ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        make_config(self.dir, "http://127.0.0.1:9")
        self.config_json = self.dir / "config.json"
        self.base = json.loads(self.config_json.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _load(self, raw: dict):
        self.config_json.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return load_config(self.config_json)

    def test_four_config_combinations_and_missing_sections(self):
        cases = [
            (False, False, None, False),
            (True, False, 120, False),
            (False, True, None, True),
            (True, True, 120, True),
        ]
        for keepalive_on, immersive_on, keepalive, immersive in cases:
            with self.subTest(keepalive=keepalive, immersive=immersive):
                raw = deepcopy(self.base)
                if keepalive_on:
                    raw["performance"] = {"keepalive_seconds": 120}
                if immersive_on:
                    raw["roleplay"] = {"immersive": True}
                loaded = self._load(raw)
                self.assertEqual(loaded.performance.keepalive_seconds, keepalive)
                self.assertEqual(loaded.roleplay.immersive, immersive)
        # Explicit null is the default, not zero or a special "off" value.
        raw = deepcopy(self.base)
        raw["performance"] = {"keepalive_seconds": None}
        loaded = self._load(raw)
        self.assertIsNone(loaded.performance.keepalive_seconds)

    def test_invalid_optional_values_are_rejected(self):
        bad_values = {
            "performance": [
                {"keepalive_seconds": 0},
                {"keepalive_seconds": -1},
                {"keepalive_seconds": True},
                {"keepalive_seconds": "120"},
                {"unknown": 1},
            ],
            "roleplay": [
                {"immersive": "true"},
                {"immersive": 1},
                {"immersive": None},
                {"unknown": True},
            ],
        }
        for section, values in bad_values.items():
            for value in values:
                with self.subTest(section=section, value=value):
                    raw = deepcopy(self.base)
                    raw[section] = value
                    with self.assertRaises(ConfigError):
                        self._load(raw)

    def test_toggle_script_only_changes_immersive_and_preserves_mode(self):
        raw = deepcopy(self.base)
        raw.pop("roleplay", None)
        self.config_json.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(self.config_json, 0o640)
        before = json.loads(self.config_json.read_text(encoding="utf-8"))
        script = ROOT / "scripts" / "immersive.py"
        status = subprocess.run(
            [sys.executable, str(script), "status", str(self.config_json)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("roleplay.immersive=off", status.stdout)
        on = subprocess.run(
            [sys.executable, str(script), "on", str(self.config_json)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(on.returncode, 0, on.stderr)
        self.assertIn("roleplay.immersive=on", on.stdout)
        self.assertIn("restart required", on.stdout)
        self.assertNotIn(TEST_TOKEN, on.stdout + on.stderr)
        self.assertNotIn(TEST_KEY, on.stdout + on.stderr)
        self.assertNotIn(raw["upstream"]["base_url"], on.stdout + on.stderr)
        after = json.loads(self.config_json.read_text(encoding="utf-8"))
        after_without_roleplay = deepcopy(after)
        after_without_roleplay.pop("roleplay", None)
        before_without_roleplay = deepcopy(before)
        before_without_roleplay.pop("roleplay", None)
        self.assertEqual(after_without_roleplay, before_without_roleplay)
        self.assertTrue(after["roleplay"]["immersive"])
        self.assertEqual(stat.S_IMODE(self.config_json.stat().st_mode), 0o640)
        same = subprocess.run(
            [sys.executable, str(script), "on", str(self.config_json)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertIn("unchanged", same.stdout)
        self.assertNotIn("restart required", same.stdout)


class ImmersivePromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.body = request_body("玩家输入")

    def test_prompt_matches_alpha8_wording(self):
        self.assertEqual(
            IMMERSIVE_PROMPT,
            "常规剧情每轮正文目标 1000～1500 字，人物状态栏、场景栏和存档不计入。"
            "保持第一人称和当前场景。用人物对话、在场者各自的行动和事情产生的后果推进剧情。"
            "其他人可以主动做事、提出异议或继续自己的计划，不要求逐个发言。"
            "只写我能感知到的信息，沿用角色卡已有的内心展示方式。不要替我说话或做决定。"
            "少写环境，不复述、不凑字。沿用原有结尾格式。"
            "查询、指令、简短互动或需要我决定时按实际需要收束，用户当轮明确要求优先。",
        )

    def test_off_payload_equals_alpha7_shape_and_has_no_prompt(self):
        default = build_gemini_request(self.body, [MODEL])
        explicit_off = build_gemini_request(self.body, [MODEL], immersive=False)
        self.assertEqual(default.payload, explicit_off.payload)
        self.assertEqual(
            explicit_off.payload["systemInstruction"],
            {"parts": [{"text": "这是测试系统指令"}]},
        )
        self.assertNotIn(IMMERSIVE_PROMPT, json.dumps(explicit_off.payload, ensure_ascii=False))

    def test_on_appends_exactly_once_after_merged_system(self):
        body = deepcopy(self.body)
        body["messages"].insert(0, {"role": "system", "content": "第二段系统说明"})
        original = deepcopy(body)
        first = build_gemini_request(body, [MODEL], immersive=True)
        second = build_gemini_request(body, [MODEL], immersive=True)
        for prepared in (first, second):
            text = prepared.payload["systemInstruction"]["parts"][0]["text"]
            self.assertEqual(
                text,
                "第二段系统说明\n\n这是测试系统指令\n\n" + IMMERSIVE_PROMPT,
            )
            self.assertEqual(text.count(IMMERSIVE_PROMPT), 1)
            self.assertEqual(
                prepared.payload["contents"],
                build_gemini_request(body, [MODEL], immersive=False).payload["contents"],
            )
        self.assertEqual(body, original)

    def test_without_system_creates_instruction_without_leading_blank(self):
        body = request_body("只给用户消息")
        body["messages"] = [m for m in body["messages"] if m["role"] != "system"]
        prepared = build_gemini_request(body, [MODEL], immersive=True)
        self.assertEqual(
            prepared.payload["systemInstruction"],
            {"parts": [{"text": IMMERSIVE_PROMPT}]},
        )


class Alpha8BodyCountingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observer = StageObserver()

    def test_body_boundaries_and_quality(self):
        cases = [
            ("正文，标点！\n【状态·甲】字段", 6, "exact"),
            ("正文\n【景】", 2, "exact"),
            ("正文\n【景】大厅", 2, "exact"),
            ("正文\n【阶段存档】\n存档", 2, "exact"),
            ("正文\n【阶段存档·增量】", 2, "exact"),
            ("正文\n【本局记录】", 2, "exact"),
            ("他说【状态·甲】后文", 10, "estimated"),
            ("正文\n```text\n第二段\n```", 5, "estimated"),
            ("只有正文 123", 7, "estimated"),
        ]
        for text, expected, quality in cases:
            with self.subTest(text=text):
                observer = StageObserver()
                observer.feed(text)
                snapshot = observer.snapshot()
                self.assertEqual(snapshot.body_chars, expected)
                self.assertEqual(snapshot.body_count_quality, quality)

    def test_cross_package_candidates_and_failed_candidates(self):
        observer = StageObserver()
        for chunk in ["正文\n【状", "态·甲", "\n后续"]:
            observer.feed(chunk)
        snapshot = observer.snapshot()
        self.assertEqual(snapshot.body_chars, 2 + len("【状态·甲") + 2)
        self.assertEqual(snapshot.body_count_quality, "estimated")

        observer = StageObserver()
        for chunk in ["正文\n【", "本局", "记录】"]:
            observer.feed(chunk)
        snapshot = observer.snapshot()
        self.assertEqual(snapshot.body_chars, 2)
        self.assertEqual(snapshot.body_count_quality, "exact")

    def test_large_and_short_bodies_are_counted_without_buffer(self):
        for length in (0, 1, 999, 1000, 1500, 1501, 2000):
            observer = StageObserver()
            observer.feed("字" * length)
            snapshot = observer.snapshot()
            self.assertEqual(snapshot.body_chars, length)
            self.assertEqual(snapshot.body_count_quality, "estimated")

    def test_body_counter_exception_marks_unknown_without_raising(self):
        with unittest_mock.patch(
            "gemini_bridge.stage._BodyCounter.feed", side_effect=RuntimeError("boom")
        ):
            self.observer.feed("正文")
        snapshot = self.observer.snapshot()
        self.assertEqual(snapshot.body_count_quality, "unknown")
        self.assertIsNone(snapshot.body_chars < 0 or None)

    def test_metrics_connection_defaults_do_not_infer_reuse(self):
        attempt = AttemptState(number=1, started_at=0.0)
        self.assertEqual(attempt.connection_mode, "unknown")
        self.assertIsNone(attempt.connect_started_at)
        self.assertEqual(_safe_extra("connection_mode", "bogus"), "unknown")
        self.assertEqual(_safe_extra("body_count_quality", "bogus"), "unknown")


class Alpha8IntegrationTests(IntegrationBase):
    async def _bridge(self, upstream_url: str, *, keepalive=None, immersive=False):
        self.counter += 1
        config = make_config(self.dir / f"alpha8-{self.counter}", upstream_url, limits=base_limits())
        config = replace(
            config,
            performance=PerformanceConfig(keepalive_seconds=keepalive),
            roleplay=RoleplayConfig(immersive=immersive),
        )
        harness = BridgeHarness(config)
        await harness.start()
        self._cleanup.append(harness)
        return harness

    async def test_immersive_toggle_reaches_upstream_payload(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        off = await self._bridge(mock.url, immersive=False)
        on = await self._bridge(mock.url, immersive=True)
        await self.post_sse(off, request_body())
        await self.post_sse(on, request_body())
        off_payload = mock.calls[0]["body"]
        on_payload = mock.calls[1]["body"]
        self.assertEqual(
            off_payload["systemInstruction"],
            {"parts": [{"text": "这是测试系统指令"}]},
        )
        self.assertEqual(
            on_payload["systemInstruction"],
            {"parts": [{"text": "这是测试系统指令\n\n" + IMMERSIVE_PROMPT}]},
        )
        self.assertEqual(off_payload["contents"], on_payload["contents"])

    async def test_new_metric_fields_do_not_log_url_headers_or_body(self):
        sentinel = "ALPHA8_BODY_SENTINEL_123"
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event(sentinel)) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self._bridge(mock.url, keepalive=120, immersive=True)
        await self.post_sse(harness, request_body(sentinel))
        rows = await harness.read_metrics()
        summary = [row for row in rows if row["event"] == "request"][-1]
        self.assertIn("connection_mode", summary)
        self.assertIn("body_chars", summary)
        self.assertIn("immersive", summary)
        serialized = json.dumps(rows, ensure_ascii=False)
        for forbidden in (
            sentinel,
            "127.0.0.1",
            "x-goog-api-key",
            "Authorization",
            TEST_KEY,
            TEST_TOKEN,
        ):
            self.assertNotIn(forbidden, serialized)

    async def test_real_reuse_after_20_seconds_default_vs_120(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        default = await self._bridge(mock.url)
        keep = await self._bridge(mock.url, keepalive=120)
        await self.post_sse(default, request_body())
        await self.post_sse(keep, request_body())
        await asyncio.sleep(20)
        await self.post_sse(default, request_body())
        await self.post_sse(keep, request_body())
        default_attempts = [r for r in await default.read_metrics() if r["event"] == "attempt"]
        keep_attempts = [r for r in await keep.read_metrics() if r["event"] == "attempt"]
        self.assertEqual([r["connection_mode"] for r in default_attempts], ["new", "new"])
        self.assertEqual([r["connection_mode"] for r in keep_attempts], ["new", "reused"])
        self.assertIsNone(keep_attempts[1]["connect_ms"])
        self.assertEqual(keep_attempts[1]["keepalive_seconds"], 120)
        self.assertIsNone(default_attempts[1]["keepalive_seconds"])
        self.assertIsNotNone(keep_attempts[1]["headers_sent_ms"])

    async def test_server_connection_close_forces_new_connection(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
                headers={"Connection": "close"},
            )

        mock = await self.start_mock(handler)
        harness = await self._bridge(mock.url, keepalive=120)
        await self.post_sse(harness, request_body())
        await self.post_sse(harness, request_body())
        attempts = [r for r in await harness.read_metrics() if r["event"] == "attempt"]
        self.assertEqual([r["connection_mode"] for r in attempts], ["new", "new"])
        self.assertEqual(len(mock.calls), 2)

    async def test_failed_connect_never_reports_reused(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        harness = await self._bridge(f"http://127.0.0.1:{port}")
        status, _ct, raw = await self.post_chat(harness, request_body())
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(raw)["error"]["code"], "upstream_connect_error")
        summary = [
            row for row in await harness.read_metrics() if row["event"] == "request"
        ][-1]
        self.assertNotEqual(summary["connection_mode"], "reused")
        self.assertEqual(summary["error_origin"], "transport")
        self.assertEqual(summary["attempts"], 1)

    async def test_first_chunk_is_written_before_second_upstream_chunk(self):
        release = asyncio.Event()

        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("第一块")))
            await release.wait()
            await response.write(sse_bytes(content_event("第二块")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self._bridge(mock.url)
        response = await self.client.post(
            self.chat_url(harness),
            json=request_body(),
            headers=harness.headers(),
            timeout=aiohttp.ClientTimeout(total=10),
        )
        try:
            received = bytearray()
            while "第一块".encode("utf-8") not in received:
                chunk = await asyncio.wait_for(response.content.readany(), 2)
                if not chunk:
                    self.fail("response closed before first chunk")
                received.extend(chunk)
            self.assertFalse(release.is_set())
            self.assertNotIn("第二块".encode("utf-8"), received)
            release.set()
            while True:
                chunk = await asyncio.wait_for(response.content.readany(), 2)
                if not chunk:
                    break
                received.extend(chunk)
        finally:
            release.set()
            response.close()
        events = []
        from gemini_bridge.stream import SSEParser
        parser = SSEParser()
        events.extend(parser.feed(bytes(received)))
        parser.finish()
        result = openai_chunks(events)
        self.assertEqual((result["text"], result["done"]), ("第一块第二块", 1))
        self.assertEqual(len(mock.calls), 1)


if __name__ == "__main__":
    unittest.main()

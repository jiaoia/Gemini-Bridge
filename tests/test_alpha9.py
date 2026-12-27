from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
import stat
import subprocess
import sys
import time
import unittest
from pathlib import Path
import tempfile

import aiohttp
from aiohttp import web

from gemini_bridge.adapter import build_gemini_request
from gemini_bridge.config import ConfigError, RoleplayConfig, load_config
from gemini_bridge.metrics import _safe_extra
from gemini_bridge.roleplay import BEATS_V1_PROMPT, IMMERSIVE_PROMPT
from gemini_bridge.session import AttemptState
from gemini_bridge.stage import StageObserver
from gemini_bridge.stream import SSEParser
from tests.helpers import (
    MODEL,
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


def production_limits(header_budget: float) -> dict:
    limits = base_limits(
        connect_header_timeout_seconds=header_budget,
        first_body_budget_seconds=35.0,
        body_idle_timeout_seconds=60.0,
        request_total_timeout_seconds=240.0,
        queue_wait_seconds=3.0,
        heartbeat_interval_seconds=10.0,
        auto_retry_503=0,
        retry_backoff_min_seconds=1.0,
        retry_backoff_max_seconds=3.0,
    )
    limits["max_concurrent_generation"] = 1
    limits["max_queued"] = 1
    return limits


class Alpha9AConfigTests(unittest.TestCase):
    def test_a0_and_a1_differ_only_in_header_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            make_config(directory, "http://127.0.0.1:9", limits=production_limits(12.0))
            path = directory / "config.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw.pop("performance", None)
            raw["roleplay"] = {"immersive": False}
            raw["limits"]["connect_header_timeout_seconds"] = 12.0
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            a0 = load_config(path)
            raw["limits"]["connect_header_timeout_seconds"] = 20.0
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            a1 = load_config(path)
        self.assertEqual(a0.limits.connect_header_timeout_seconds, 12.0)
        self.assertEqual(a1.limits.connect_header_timeout_seconds, 20.0)
        self.assertIsNone(a0.performance.keepalive_seconds)
        self.assertIsNone(a1.performance.keepalive_seconds)
        self.assertFalse(a0.roleplay.immersive)
        self.assertFalse(a1.roleplay.immersive)
        self.assertEqual(
            {k: v for k, v in a0.limits.__dict__.items() if k != "connect_header_timeout_seconds"},
            {k: v for k, v in a1.limits.__dict__.items() if k != "connect_header_timeout_seconds"},
        )


class Alpha9AObservabilityTests(IntegrationBase):
    async def _ok_mock(self) -> MockUpstream:
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        return await self.start_mock(handler)

    async def test_request_and_attempt_metadata_cold_start_and_token_limit(self):
        mock = await self._ok_mock()
        harness = await self.start_bridge(
            mock.url, limits=base_limits(connect_header_timeout_seconds=12.0)
        )
        # Invalid JSON is an inbound request but has no upstream attempt and
        # must not consume the process's cold-start marker.
        async with self.client.post(
            self.chat_url(harness),
            data=b"{not-json",
            headers=harness.headers(),
            timeout=aiohttp.ClientTimeout(total=5),
        ) as response:
            self.assertEqual(response.status, 400)
            await response.read()

        bodies = [
            request_body("你好", max_tokens=321),
            request_body("你好", max_completion_tokens=654),
            request_body("你好"),
        ]
        expected_input_chars = sum(len(m["content"]) for m in bodies[0]["messages"])
        for body in bodies:
            status, result, _ = await self.post_sse(harness, body)
            self.assertEqual(status, 200)
            self.assertEqual(result["finish_reasons"], ["stop"])

        rows = await harness.read_metrics()
        requests = [row for row in rows if row["event"] == "request"]
        attempts = [row for row in rows if row["event"] == "attempt"]
        self.assertEqual(len(requests), 4)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(requests[0]["attempts"], 0)
        self.assertFalse(requests[0]["cold_start"])
        self.assertIsNone(requests[0]["input_chars"])
        self.assertIsNone(requests[0]["message_count"])
        self.assertEqual(requests[0]["downstream_http_status"], 400)
        for index, request in enumerate(requests[1:]):
            self.assertEqual(request["input_chars"], expected_input_chars)
            self.assertEqual(request["message_count"], 2)
            self.assertEqual(request["length_mode"], "off")
            self.assertEqual(request["prompt_injections"], 0)
            self.assertEqual(request["header_limit_s"], 12.0)
            self.assertEqual(request["cold_start"], index == 0)
            self.assertEqual(attempts[index]["cold_start"], index == 0)
            self.assertEqual(attempts[index]["input_chars"], expected_input_chars)
            self.assertEqual(attempts[index]["message_count"], 2)
            self.assertEqual(attempts[index]["length_mode"], "off")
            self.assertEqual(attempts[index]["prompt_injections"], 0)
            self.assertEqual(attempts[index]["header_limit_s"], 12.0)
        self.assertEqual(
            [request["max_output_tokens"] for request in requests[1:]],
            [321, 654, None],
        )
        self.assertEqual(
            [attempt["max_output_tokens"] for attempt in attempts],
            [321, 654, None],
        )

    async def test_downstream_status_is_actual_response_not_upstream_code(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            call = len(mock.calls)
            if call == 1:
                return web.Response(status=503, text="upstream")
            error = sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}})
            if call == 2:
                return web.Response(body=error, content_type="text/event-stream")
            if call == 3:
                return web.Response(
                    body=sse_bytes(content_event("已出字")) + error,
                    content_type="text/event-stream",
                )
            return web.Response(
                body=sse_bytes(content_event("成功")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status1, _ct1, raw1 = await self.post_chat(harness, request_body("direct"))
        self.assertEqual(status1, 503)
        self.assertEqual(json.loads(raw1)["error"]["code"], "upstream_503")
        status2, _ct2, raw2 = await self.post_chat(harness, request_body("pre"))
        self.assertEqual(status2, 503)
        self.assertEqual(json.loads(raw2)["error"]["code"], "upstream_503")
        status3, result3, _ = await self.post_sse(harness, request_body("post"))
        self.assertEqual(status3, 200)
        self.assertEqual(result3["text"], "已出字")
        self.assertEqual(result3["errors"][-1]["code"], "upstream_503")
        self.assertEqual(result3["done"], 0)
        status4, result4, _ = await self.post_sse(harness, request_body("ok"))
        self.assertEqual(status4, 200)
        self.assertEqual(result4["text"], "成功")
        self.assertEqual(result4["done"], 1)

        requests = [r for r in await harness.read_metrics() if r["event"] == "request"]
        self.assertEqual([r["downstream_http_status"] for r in requests], [503, 503, 200, 200])
        self.assertEqual([r["committed"] for r in requests], [False, False, True, True])
        self.assertEqual([r["attempts"] for r in requests], [1, 1, 1, 1])
        self.assertEqual(len(mock.calls), 4)
        self.assertEqual(requests[2]["upstream_http_status"], 200)
        self.assertEqual(requests[2]["error_origin"], "sse")
        self.assertEqual([r["outcome"] for r in requests], ["error", "error", "error", "ok"])

    async def test_heartbeats_do_not_refresh_first_body_budget(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            try:
                for _ in range(8):
                    await response.write(b": keepalive\n\n")
                    await asyncio.sleep(0.1)
            except (aiohttp.ClientConnectionError, ConnectionResetError):
                pass
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(
            mock.url,
            limits=base_limits(
                connect_header_timeout_seconds=0.5,
                first_body_budget_seconds=0.65,
                body_idle_timeout_seconds=0.5,
                request_total_timeout_seconds=5.0,
            ),
        )
        status, _ct, raw = await self.post_chat(harness, request_body("heartbeat-only"))
        self.assertEqual(status, 504)
        self.assertEqual(json.loads(raw)["error"]["code"], "first_body_timeout")
        summary = [r for r in await harness.read_metrics() if r["event"] == "request"][-1]
        self.assertIsNone(summary["first_write_ms"])
        self.assertEqual(summary["downstream_http_status"], 504)
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(len(mock.calls), 1)

    async def _post_raw(self, harness: BridgeHarness, body: dict, timeout: float = 40.0):
        async with self.client.post(
            self.chat_url(harness),
            json=body,
            headers=harness.headers(),
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            return response.status, response.headers.get("Content-Type", ""), await response.read()

    async def test_real_header_budget_11_13_19_21_seconds(self):
        delays = (11.0, 13.0, 19.0, 21.0)
        mocks: dict[float, MockUpstream] = {}
        for delay in delays:
            async def handler(
                request: web.Request,
                body: dict,
                mock: MockUpstream,
                delay: float = delay,
            ):
                await asyncio.sleep(delay)
                return web.Response(
                    body=sse_bytes(content_event("验收正文"))
                    + sse_bytes(finish_event("STOP")),
                    content_type="text/event-stream",
                )

            mocks[delay] = await self.start_mock(handler)

        jobs = []
        for budget in (12.0, 20.0):
            for delay in delays:
                harness = await self.start_bridge(
                    mocks[delay].url,
                    limits=production_limits(budget),
                )
                jobs.append((budget, delay, harness))

        async def one(budget: float, delay: float, harness: BridgeHarness):
            status, content_type, raw = await self._post_raw(
                harness, request_body("header-budget")
            )
            result = None
            if status == 200:
                parser = SSEParser()
                events = parser.feed(raw)
                parser.finish()
                result = openai_chunks(events)
            else:
                result = json.loads(raw)
            summary = [
                row
                for row in await harness.read_metrics()
                if row["event"] == "request"
            ][-1]
            return budget, delay, status, result, summary

        results = await asyncio.gather(*(one(*job) for job in jobs))
        expectations = {
            (12.0, 11.0): True,
            (12.0, 13.0): False,
            (12.0, 19.0): False,
            (12.0, 21.0): False,
            (20.0, 11.0): True,
            (20.0, 13.0): True,
            (20.0, 19.0): True,
            (20.0, 21.0): False,
        }
        for budget, delay, status, result, summary in results:
            expected_success = expectations[(budget, delay)]
            with self.subTest(budget=budget, delay=delay):
                self.assertEqual(summary["attempts"], 1)
                self.assertEqual(summary["header_limit_s"], budget)
                if expected_success:
                    self.assertEqual(status, 200)
                    self.assertEqual(result["text"], "验收正文")
                    self.assertEqual(result["finish_reasons"], ["stop"])
                    self.assertEqual(result["done"], 1)
                    self.assertEqual(summary["downstream_http_status"], 200)
                    self.assertEqual(summary["error_code"], None)
                else:
                    self.assertEqual(status, 504)
                    self.assertEqual(result["error"]["code"], "header_timeout")
                    self.assertEqual(summary["downstream_http_status"], 504)
                    self.assertEqual(summary["outcome"], "error")
        self.assertEqual(len([m for m in mocks.values() for _ in m.calls]), 8)

    async def test_immediate_headers_then_13_second_body_succeeds(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await asyncio.sleep(13.0)
            await response.write(sse_bytes(content_event("延迟正文")))
            await response.write(sse_bytes(finish_event("STOP")))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        jobs = []
        for budget in (12.0, 20.0):
            harness = await self.start_bridge(
                mock.url, limits=production_limits(budget)
            )
            jobs.append((budget, harness))

        async def one(budget: float, harness: BridgeHarness):
            started = time.monotonic()
            status, result, _ = await self.post_sse(
                harness, request_body("slow-body"), timeout=30.0
            )
            elapsed = time.monotonic() - started
            summary = [
                row
                for row in await harness.read_metrics()
                if row["event"] == "request"
            ][-1]
            return budget, status, result, elapsed, summary

        results = await asyncio.gather(*(one(*job) for job in jobs))
        for budget, status, result, elapsed, summary in results:
            with self.subTest(budget=budget):
                self.assertEqual(status, 200)
                self.assertEqual(result["text"], "延迟正文")
                self.assertEqual(result["finish_reasons"], ["stop"])
                self.assertEqual(result["done"], 1)
                self.assertEqual(summary["downstream_http_status"], 200)
                self.assertLess(summary["header_ms"], 1000.0)
                self.assertGreaterEqual(summary["first_body_ms"], 12000.0)
                self.assertGreaterEqual(elapsed, 12.0)
                self.assertEqual(summary["attempts"], 1)


class Alpha9BConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        make_config(self.dir, "http://127.0.0.1:9", limits=production_limits(12.0))
        self.path = self.dir / "config.json"
        self.raw = json.loads(self.path.read_text(encoding="utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self, roleplay):
        raw = json.loads(json.dumps(self.raw))
        raw["roleplay"] = roleplay
        self.path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return load_config(self.path)

    def test_strategy_defaults_and_effective_modes(self):
        cases = [
            ({"immersive": True}, "legacy"),
            ({"immersive": True, "length_strategy": "legacy"}, "legacy"),
            ({"immersive": True, "length_strategy": "beats_v1"}, "beats_v1"),
            ({"immersive": False}, "off"),
            ({"immersive": False, "length_strategy": "beats_v1"}, "off"),
        ]
        for roleplay, expected in cases:
            with self.subTest(roleplay=roleplay):
                loaded = self._load(roleplay)
                self.assertEqual(loaded.roleplay.length_mode, expected)
        self.assertEqual(self._load({"immersive": True}).roleplay.length_strategy, None)

    def test_invalid_strategy_is_rejected(self):
        for value in (None, "", "legacy2", True, 1, [], "LEGACY"):
            with self.subTest(value=value):
                with self.assertRaises(ConfigError):
                    self._load({"immersive": True, "length_strategy": value})

    def test_toggle_script_preserves_length_strategy(self):
        raw = json.loads(json.dumps(self.raw))
        raw["roleplay"] = {"immersive": True, "length_strategy": "beats_v1"}
        self.path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(self.path, 0o640)
        script = ROOT / "scripts" / "immersive.py"
        off = subprocess.run(
            [sys.executable, str(script), "off", str(self.path)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(off.returncode, 0, off.stderr)
        after_off = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertFalse(after_off["roleplay"]["immersive"])
        self.assertEqual(after_off["roleplay"]["length_strategy"], "beats_v1")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o640)
        on = subprocess.run(
            [sys.executable, str(script), "on", str(self.path)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(on.returncode, 0, on.stderr)
        after_on = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertTrue(after_on["roleplay"]["immersive"])
        self.assertEqual(after_on["roleplay"]["length_strategy"], "beats_v1")


class Alpha9BPromptTests(unittest.TestCase):
    def setUp(self):
        self.body = request_body("玩家输入")

    def test_beats_v1_prompt_exact_wording(self):
        self.assertEqual(
            BEATS_V1_PROMPT,
            "常规剧情按第一人称连续写四段相互衔接的进展，每段约 250～350 字，正文合计 1000～1500 字。"
            "先回应我刚才的行动，再让在场人物按各自目标行动或交谈，写出行动造成的变化，最后让变化影响下一步处境。"
            "几段可以发生在同一地点。用对话和行动展开，不写段落编号、字数说明或提纲。"
            "不要重复环境，不替我说话或决定。正文结束后按原格式写状态和场景，栏位不计字数。"
            "遇到必须由我决定的节点就停。查询、存档和我明确要求简短时遵从当轮要求。",
        )

    def test_off_legacy_and_beats_are_exclusive_and_input_chars_unchanged(self):
        original = json.loads(json.dumps(self.body))
        off = build_gemini_request(self.body, [MODEL])
        legacy = build_gemini_request(self.body, [MODEL], immersive=True)
        legacy_explicit = build_gemini_request(
            self.body, [MODEL], immersive=True, length_strategy="legacy"
        )
        beats = build_gemini_request(
            self.body, [MODEL], immersive=True, length_strategy="beats_v1"
        )
        off_with_strategy = build_gemini_request(
            self.body, [MODEL], immersive=False, length_strategy="beats_v1"
        )
        self.assertEqual(legacy.payload, legacy_explicit.payload)
        self.assertEqual(off.payload, off_with_strategy.payload)
        self.assertEqual(off.length_mode, "off")
        self.assertEqual(legacy.length_mode, "legacy")
        self.assertEqual(beats.length_mode, "beats_v1")
        self.assertEqual([off.prompt_injections, legacy.prompt_injections, beats.prompt_injections], [0, 1, 1])
        legacy_text = legacy.payload["systemInstruction"]["parts"][0]["text"]
        beats_text = beats.payload["systemInstruction"]["parts"][0]["text"]
        self.assertEqual(legacy_text, "这是测试系统指令\n\n" + IMMERSIVE_PROMPT)
        self.assertEqual(beats_text, "这是测试系统指令\n\n" + BEATS_V1_PROMPT)
        self.assertEqual(legacy_text.count(IMMERSIVE_PROMPT), 1)
        self.assertNotIn(BEATS_V1_PROMPT, legacy_text)
        self.assertEqual(beats_text.count(BEATS_V1_PROMPT), 1)
        self.assertNotIn(IMMERSIVE_PROMPT, beats_text)
        for prepared in (off, legacy, beats):
            self.assertEqual(prepared.payload["contents"], off.payload["contents"])
            self.assertNotIn(IMMERSIVE_PROMPT, json.dumps(off.payload, ensure_ascii=False))
            self.assertEqual(prepared.input_chars, sum(len(m["content"]) for m in self.body["messages"]))
        self.assertEqual(original, self.body)

    def test_repeated_construction_does_not_duplicate_prompt(self):
        body = json.loads(json.dumps(self.body))
        body["messages"].insert(0, {"role": "system", "content": "第二段系统说明"})
        for strategy, prompt in (("legacy", IMMERSIVE_PROMPT), ("beats_v1", BEATS_V1_PROMPT)):
            with self.subTest(strategy=strategy):
                first = build_gemini_request(
                    body, [MODEL], immersive=True, length_strategy=strategy
                )
                second = build_gemini_request(
                    body, [MODEL], immersive=True, length_strategy=strategy
                )
                for prepared in (first, second):
                    text = prepared.payload["systemInstruction"]["parts"][0]["text"]
                    self.assertTrue(text.endswith("\n\n" + prompt))
                    self.assertEqual(text.count(prompt), 1)
                self.assertEqual(first.payload, second.payload)

    def test_invalid_direct_strategy_is_a_request_validation_error(self):
        from gemini_bridge.adapter import RequestValidationError
        with self.assertRaises(RequestValidationError) as caught:
            build_gemini_request(
                self.body, [MODEL], immersive=True, length_strategy="beats_v2"
            )
        self.assertEqual(caught.exception.code, "invalid_length_strategy")


class Alpha9BIntegrationTests(IntegrationBase):
    async def test_beats_v1_upstream_payload_metrics_and_token_limit(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        self.counter += 1
        config = make_config(
            self.dir / f"alpha9b-{self.counter}", mock.url, limits=base_limits()
        )
        config = replace(
            config,
            roleplay=RoleplayConfig(immersive=True, length_strategy="beats_v1"),
        )
        harness = BridgeHarness(config)
        await harness.start()
        self._cleanup.append(harness)
        body = request_body("捕获验证", max_tokens=4096)
        status, result, _ = await self.post_sse(harness, body)
        self.assertEqual(status, 200)
        self.assertEqual(result["finish_reasons"], ["stop"])
        payload = mock.calls[0]["body"]
        text = payload["systemInstruction"]["parts"][0]["text"]
        self.assertTrue(text.endswith("\n\n" + BEATS_V1_PROMPT))
        self.assertEqual(text.count(BEATS_V1_PROMPT), 1)
        self.assertNotIn(IMMERSIVE_PROMPT, text)
        self.assertEqual(len(mock.calls), 1)
        rows = await harness.read_metrics()
        request = [r for r in rows if r["event"] == "request"][-1]
        attempt = [r for r in rows if r["event"] == "attempt"][-1]
        self.assertEqual(request["length_mode"], "beats_v1")
        self.assertTrue(request["immersive"])
        self.assertEqual(request["max_output_tokens"], 4096)
        self.assertEqual(request["prompt_injections"], 1)
        self.assertEqual(attempt["length_mode"], "beats_v1")
        self.assertEqual(attempt["max_output_tokens"], 4096)
        self.assertEqual(attempt["prompt_injections"], 1)
        self.assertEqual(request["input_chars"], sum(len(m["content"]) for m in body["messages"]))
        self.assertEqual(request["message_count"], len(body["messages"]))

    async def test_1200_chars_then_sse_503_is_an_error_not_target_success(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse_bytes(content_event("字" * 1200)))
            await response.write(sse_bytes({"error": {"code": 503, "status": "UNAVAILABLE"}}))
            await response.write_eof()
            return response

        mock = await self.start_mock(handler)
        harness = await self.start_bridge(mock.url)
        status, result, _ = await self.post_sse(harness, request_body("fail-after-1200"))
        self.assertEqual(status, 200)
        self.assertEqual(result["text"], "字" * 1200)
        self.assertEqual(result["errors"][-1]["code"], "upstream_503")
        summary = [r for r in await harness.read_metrics() if r["event"] == "request"][-1]
        self.assertEqual(summary["outcome"], "error")
        self.assertTrue(summary["committed"])
        self.assertEqual(summary["body_chars"], 1200)
        self.assertEqual(summary["attempts"], 1)


class Alpha9BBodyBoundaryTests(unittest.TestCase):
    def test_split_long_body_stops_at_first_status_and_keeps_all_text(self):
        body = "字" * 1200
        suffix = (
            "\n【状态·甲】...\n【状态·乙】...\n"
            "```text\n状态\n【阶段存档】不计数\n```\n"
            "【景】图书馆·第2日·夜"
        )
        chunks = [body[:333], body[333:777], body[777:], suffix[:17], suffix[17:]]
        observer = StageObserver()
        for chunk in chunks:
            observer.feed(chunk)
        snapshot = observer.snapshot()
        self.assertEqual(snapshot.body_chars, 1200)
        self.assertEqual(snapshot.body_count_quality, "exact")
        self.assertEqual(snapshot.last_stage, "SCENE_BODY")
        self.assertTrue(snapshot.seen_npc)
        self.assertTrue(snapshot.seen_scene)
        self.assertEqual(snapshot.written_chars, len(body + suffix))


class Alpha9AMetricValidationTests(unittest.TestCase):
    def test_new_safe_fields_validation(self):
        self.assertEqual(_safe_extra("header_limit_s", 12), 12.0)
        self.assertIsNone(_safe_extra("header_limit_s", 0))
        self.assertEqual(_safe_extra("length_mode", "off"), "off")
        self.assertEqual(_safe_extra("length_mode", "bogus"), "unknown")
        self.assertEqual(_safe_extra("input_chars", 123), 123)
        self.assertIsNone(_safe_extra("input_chars", -1))
        self.assertEqual(_safe_extra("message_count", 14), 14)
        self.assertIsNone(_safe_extra("message_count", True))
        self.assertIs(_safe_extra("cold_start", True), True)
        self.assertIs(_safe_extra("cold_start", "yes"), False)
        self.assertEqual(_safe_extra("max_output_tokens", 4000), 4000)
        self.assertIsNone(_safe_extra("max_output_tokens", 0))
        self.assertEqual(_safe_extra("prompt_injections", 1), 1)
        self.assertIsNone(_safe_extra("prompt_injections", 2))
        self.assertEqual(_safe_extra("downstream_http_status", 503), 503)
        self.assertIsNone(_safe_extra("downstream_http_status", 99))
        self.assertIsNone(_safe_extra("downstream_http_status", None))


if __name__ == "__main__":
    unittest.main()

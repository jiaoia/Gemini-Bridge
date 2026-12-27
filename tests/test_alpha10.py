from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from gemini_bridge.adapter import RequestValidationError, build_gemini_request
from gemini_bridge.config import ConfigError, RoleplayConfig, load_config
from gemini_bridge.history_cleanup import cleanup_history
from gemini_bridge.metrics import _safe_extra
from gemini_bridge.roleplay import BEATS_V1_PROMPT, IMMERSIVE_PROMPT, USER_TAIL_V1_PROMPT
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
    sse_bytes,
)
from tests.test_integration import IntegrationBase

ROOT = Path(__file__).resolve().parents[1]

BODY_X = "正文X\n\n"
TAIL_X = (
    "```text\n"
    "【状态·甲】疼痛 无｜服从 无｜恐惧 无\n"
    "身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n"
    "【景】大厅·第1日·夜\n"
    "```"
)
BODY_Y = "正文Y\n\n"
TAIL_Y = (
    "```text\n"
    "【状态·乙】疼痛 有｜服从 高｜恐惧 低\n"
    "身:受伤｜衣:无｜规:无｜欠:无｜心:「坏」\n"
    "【景】房间·第1日·夜\n"
    "```"
)
BLOCK_X = BODY_X + TAIL_X
BLOCK_Y = BODY_Y + TAIL_Y


def body(messages: list[dict], **extra):
    value = {"model": MODEL, "stream": True, "messages": messages}
    value.update(extra)
    return value


class Alpha10ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        make_config(self.dir, "http://127.0.0.1:9", limits=base_limits())
        self.path = self.dir / "config.json"
        self.raw = json.loads(self.path.read_text(encoding="utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self, roleplay):
        raw = deepcopy(self.raw)
        if roleplay is None:
            raw.pop("roleplay", None)
        else:
            raw["roleplay"] = roleplay
        self.path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return load_config(self.path)

    def test_new_fields_and_effective_mode(self):
        cases = [
            (None, "off", None, False, "off"),
            ({"immersive": True}, "legacy", None, False, "off"),
            (
                {"immersive": True, "length_strategy": "user_tail_v1"},
                "user_tail_v1",
                None,
                False,
                "off",
            ),
            (
                {
                    "immersive": True,
                    "length_strategy": "user_tail_v1",
                    "output_budget_tokens": 8000,
                    "history_cleanup": "dedupe_v1",
                },
                "user_tail_v1",
                8000,
                True,
                "dedupe_v1",
            ),
            (
                {
                    "immersive": False,
                    "length_strategy": "user_tail_v1",
                    "output_budget_tokens": 8000,
                    "history_cleanup": "dedupe_v1",
                },
                "off",
                None,
                False,
                "off",
            ),
            (
                {"immersive": True, "length_strategy": "beats_v1", "history_cleanup": "dedupe_v1"},
                "beats_v1",
                None,
                False,
                "off",
            ),
        ]
        for roleplay, mode, budget, enabled, cleanup in cases:
            with self.subTest(roleplay=roleplay):
                loaded = self._load(roleplay)
                self.assertEqual(loaded.roleplay.length_mode, mode)
                self.assertEqual(loaded.roleplay.effective_output_budget_tokens, budget)
                self.assertIs(loaded.roleplay.output_budget_enabled, enabled)
                self.assertEqual(loaded.roleplay.history_cleanup_mode, cleanup)
        loaded = self._load({"immersive": True, "length_strategy": "user_tail_v1", "history_cleanup": "off"})
        self.assertEqual(loaded.roleplay.history_cleanup_mode, "off")
        self.assertIsNone(loaded.roleplay.output_budget_tokens)

    def test_bad_budget_and_cleanup_values_are_rejected(self):
        for value in (True, False, "8000", 0, 1, 4000, 4096, 8001, 8000.0):
            with self.subTest(budget=value):
                with self.assertRaises(ConfigError):
                    self._load({"immersive": True, "length_strategy": "user_tail_v1", "output_budget_tokens": value})
        for value in (None, "", "off2", "dedupe", "DEDUPE_V1", True, 1):
            with self.subTest(cleanup=value):
                with self.assertRaises(ConfigError):
                    self._load({"immersive": True, "length_strategy": "user_tail_v1", "history_cleanup": value})

    def test_toggle_preserves_new_fields_and_status_is_effective_only(self):
        raw = deepcopy(self.raw)
        raw["roleplay"] = {
            "immersive": True,
            "length_strategy": "user_tail_v1",
            "output_budget_tokens": 8000,
            "history_cleanup": "dedupe_v1",
        }
        raw["limits"]["connect_header_timeout_seconds"] = 20.0
        self.path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(self.path, 0o640)
        script = ROOT / "scripts" / "immersive.py"
        status = subprocess.run(
            [sys.executable, str(script), "status", str(self.path)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("roleplay.length_mode=user_tail_v1", status.stdout)
        self.assertIn("roleplay.output_budget=8000", status.stdout)
        self.assertIn("roleplay.history_cleanup=dedupe_v1", status.stdout)
        self.assertIn("limits.connect_header_timeout_seconds=20", status.stdout)
        self.assertNotIn(TEST_TOKEN, status.stdout + status.stderr)
        self.assertNotIn(TEST_KEY, status.stdout + status.stderr)
        self.assertNotIn(raw["upstream"]["base_url"], status.stdout + status.stderr)
        off = subprocess.run(
            [sys.executable, str(script), "off", str(self.path)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(off.returncode, 0, off.stderr)
        after_off = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(after_off["roleplay"], {
            "immersive": False,
            "length_strategy": "user_tail_v1",
            "output_budget_tokens": 8000,
            "history_cleanup": "dedupe_v1",
        })
        off_status = subprocess.run(
            [sys.executable, str(script), "status", str(self.path)],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertIn("roleplay.immersive=off", off_status.stdout)
        self.assertIn("roleplay.length_mode=off", off_status.stdout)
        self.assertIn("roleplay.output_budget=off", off_status.stdout)
        self.assertIn("roleplay.history_cleanup=off", off_status.stdout)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o640)


class Alpha10TailPromptTests(unittest.TestCase):
    def test_prompt_exact(self):
        self.assertEqual(USER_TAIL_V1_PROMPT, "（正文 1000–1400 字，优先输出完整状态栏及最终【景】。）")

    def test_last_user_only_and_input_unchanged(self):
        messages = [
            {"role": "system", "content": "系统一"},
            {"role": "system", "name": "example_user", "content": "示例输入"},
            {"role": "user", "content": "旧用户"},
            {"role": "assistant", "content": "旧回复"},
            {"role": "user", "content": "现在"},
        ]
        original = deepcopy(messages)
        prepared = build_gemini_request(
            body(messages), [MODEL], immersive=True, length_strategy="user_tail_v1"
        )
        self.assertEqual(messages, original)
        self.assertEqual(prepared.payload["contents"][-1]["parts"][0]["text"], "现在\n\n" + USER_TAIL_V1_PROMPT)
        self.assertEqual(prepared.payload["contents"][0]["parts"][0]["text"], "旧用户")
        self.assertEqual(prepared.length_mode, "user_tail_v1")
        self.assertEqual(prepared.prompt_injections, 1)
        self.assertIsNone(prepared.prompt_skip_reason)
        self.assertEqual(prepared.input_chars, sum(len(m["content"]) for m in original))
        self.assertEqual(prepared.message_count, len(original))
        system_text = prepared.payload["systemInstruction"]["parts"][0]["text"]
        self.assertEqual(system_text, "系统一\n\n[示例输入]\n示例输入")
        self.assertNotIn(IMMERSIVE_PROMPT, system_text)
        self.assertNotIn(BEATS_V1_PROMPT, system_text)
        self.assertNotIn(USER_TAIL_V1_PROMPT, system_text)

    def test_last_assistant_and_already_present_are_skipped(self):
        assistant_last = body([
            {"role": "user", "content": "问"},
            {"role": "assistant", "content": "答"},
        ])
        prepared = build_gemini_request(
            assistant_last, [MODEL], immersive=True, length_strategy="user_tail_v1"
        )
        self.assertEqual(prepared.prompt_injections, 0)
        self.assertEqual(prepared.prompt_skip_reason, "last_assistant")
        self.assertEqual(prepared.payload["contents"][-2]["parts"][0]["text"], "答")
        self.assertEqual(prepared.payload["contents"][-1], {"role": "user", "parts": [{"text": "请继续。"}]})
        already = body([
            {"role": "user", "content": "问\n\n" + USER_TAIL_V1_PROMPT},
        ])
        prepared = build_gemini_request(
            already, [MODEL], immersive=True, length_strategy="user_tail_v1"
        )
        self.assertEqual(prepared.payload["contents"][-1]["parts"][0]["text"], "问\n\n" + USER_TAIL_V1_PROMPT)
        self.assertEqual(prepared.prompt_injections, 0)
        self.assertEqual(prepared.prompt_skip_reason, "already_present")

    def test_legacy_beats_off_and_repeated_construction_unchanged(self):
        messages = [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "问"},
        ]
        base = body(messages)
        off = build_gemini_request(base, [MODEL])
        legacy = build_gemini_request(base, [MODEL], immersive=True)
        beats = build_gemini_request(base, [MODEL], immersive=True, length_strategy="beats_v1")
        first = build_gemini_request(base, [MODEL], immersive=True, length_strategy="user_tail_v1")
        second = build_gemini_request(base, [MODEL], immersive=True, length_strategy="user_tail_v1")
        self.assertEqual(off.payload, build_gemini_request(base, [MODEL], immersive=False, length_strategy="user_tail_v1").payload)
        self.assertEqual(first.payload, second.payload)
        self.assertEqual(first.payload["contents"][-1]["parts"][0]["text"].count(USER_TAIL_V1_PROMPT), 1)
        self.assertEqual(legacy.length_mode, "legacy")
        self.assertEqual(beats.length_mode, "beats_v1")
        self.assertEqual(beats.prompt_injections, 1)
        self.assertIn(BEATS_V1_PROMPT, beats.payload["systemInstruction"]["parts"][0]["text"])
        self.assertNotIn(USER_TAIL_V1_PROMPT, json.dumps(legacy.payload, ensure_ascii=False))


class Alpha10TrailingSystemTailPromptTests(unittest.TestCase):
    def build(self, messages, *, immersive=True, max_tokens=None):
        extra = {}
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        return build_gemini_request(
            body(messages, **extra),
            [MODEL],
            immersive=immersive,
            length_strategy="user_tail_v1",
            output_budget_tokens=8000,
            history_cleanup="off",
        )

    def contents(self, prepared):
        return [
            (turn["role"], [part["text"] for part in turn["parts"]])
            for turn in prepared.payload["contents"]
        ]

    def assert_prompt_count(self, prepared, expected):
        rendered = json.dumps(prepared.payload, ensure_ascii=False)
        self.assertEqual(rendered.count(USER_TAIL_V1_PROMPT), expected)

    def test_basic_sequences_still_inject_once(self):
        cases = [
            (
                "system_user",
                [
                    {"role": "system", "content": "s0"},
                    {"role": "user", "content": "u1"},
                ],
                "s0",
                [("user", ["u1\n\n" + USER_TAIL_V1_PROMPT])],
            ),
            (
                "system_user_assistant_user",
                [
                    {"role": "system", "content": "s0"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                ],
                "s0",
                [
                    ("user", ["u1"]),
                    ("model", ["a1"]),
                    ("user", ["u2\n\n" + USER_TAIL_V1_PROMPT]),
                ],
            ),
        ]
        for name, messages, system_text, contents in cases:
            with self.subTest(name=name):
                prepared = self.build(messages)
                self.assertEqual(prepared.payload["systemInstruction"]["parts"][0]["text"], system_text)
                self.assertEqual(self.contents(prepared), contents)
                self.assertEqual(prepared.prompt_injections, 1)
                self.assertIsNone(prepared.prompt_skip_reason)
                self.assert_prompt_count(prepared, 1)

    def test_trailing_system_after_last_user_injects_once(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "system", "content": "s1"},
        ]
        original = deepcopy(messages)
        prepared = self.build(messages)
        self.assertEqual(messages, original)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(
            self.contents(prepared),
            [
                ("user", ["u1"]),
                ("model", ["a1"]),
                ("user", ["u2\n\n" + USER_TAIL_V1_PROMPT]),
            ],
        )
        self.assertEqual(prepared.prompt_injections, 1)
        self.assertIsNone(prepared.prompt_skip_reason)
        self.assert_prompt_count(prepared, 1)
        self.assertEqual(prepared.max_output_tokens, 8000)
        self.assertIs(prepared.output_budget_applied, True)

    def test_multiple_trailing_systems_still_inject_once(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
        ]
        prepared = self.build(messages)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1\n\ns2",
        )
        self.assertEqual(
            self.contents(prepared),
            [("user", ["u1\n\n" + USER_TAIL_V1_PROMPT])],
        )
        self.assertEqual(prepared.prompt_injections, 1)
        self.assertIsNone(prepared.prompt_skip_reason)
        self.assert_prompt_count(prepared, 1)

    def test_already_present_before_trailing_system_is_not_duplicated(self):
        user_text = "u2\n\n" + USER_TAIL_V1_PROMPT
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": user_text},
            {"role": "system", "content": "s1"},
        ]
        prepared = self.build(messages)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(
            self.contents(prepared),
            [
                ("user", ["u1"]),
                ("model", ["a1"]),
                ("user", [user_text]),
            ],
        )
        self.assertEqual(prepared.prompt_injections, 0)
        self.assertEqual(prepared.prompt_skip_reason, "already_present")
        self.assert_prompt_count(prepared, 1)

    def test_assistant_before_trailing_system_is_not_bypassed(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "system", "content": "s1"},
        ]
        prepared = self.build(messages)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(
            self.contents(prepared),
            [("user", ["u1"]), ("model", ["a1"]), ("user", ["请继续。"])],
        )
        self.assertEqual(prepared.prompt_injections, 0)
        self.assertEqual(prepared.prompt_skip_reason, "last_assistant")
        self.assert_prompt_count(prepared, 0)

    def test_system_between_users_injects_latest_user_only(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "s1"},
            {"role": "user", "content": "u2"},
        ]
        prepared = self.build(messages)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(
            self.contents(prepared),
            [("user", ["u1\n\nu2\n\n" + USER_TAIL_V1_PROMPT])],
        )
        self.assertEqual(prepared.prompt_injections, 1)
        self.assertIsNone(prepared.prompt_skip_reason)
        self.assert_prompt_count(prepared, 1)

    def test_immersive_false_with_trailing_system_does_not_inject(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "s1"},
        ]
        prepared = self.build(messages, immersive=False)
        self.assertEqual(
            prepared.payload["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(self.contents(prepared), [("user", ["u1"])])
        self.assertEqual(prepared.prompt_injections, 0)
        self.assertIsNone(prepared.prompt_skip_reason)
        self.assertFalse(prepared.output_budget_enabled)
        self.assert_prompt_count(prepared, 0)

    def test_only_system_still_rejected(self):
        with self.assertRaises(RequestValidationError) as caught:
            self.build([{"role": "system", "content": "s0"}])
        self.assertEqual(caught.exception.code, "no_conversation")

    def test_non_whitelisted_model_still_rejected(self):
        with self.assertRaises(RequestValidationError) as caught:
            build_gemini_request(
                body(
                    [{"role": "system", "content": "s0"}, {"role": "user", "content": "u1"}],
                    model="gemini-3.1-flash-lite",
                ),
                [MODEL],
                immersive=True,
                length_strategy="user_tail_v1",
                output_budget_tokens=8000,
                history_cleanup="off",
            )
        self.assertEqual(caught.exception.code, "unsupported_model")

    def test_output_budget_matrix_unchanged_with_trailing_system(self):
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "s1"},
        ]
        cases = [
            (None, 8000, True, True),
            (4000, 8000, True, True),
            (8000, 8000, True, True),
            (4096, 4096, True, False),
            (2048, 2048, True, False),
        ]
        for incoming, final, enabled, applied in cases:
            with self.subTest(incoming=incoming):
                prepared = self.build(messages, max_tokens=incoming)
                self.assertEqual(prepared.max_output_tokens, final)
                self.assertEqual(prepared.client_max_output_tokens, incoming)
                self.assertIs(prepared.output_budget_enabled, enabled)
                self.assertIs(prepared.output_budget_applied, applied)


class Alpha10BudgetTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "问"},
        ]

    def test_budget_matrix(self):
        cases = [
            (None, 8000, True, True),
            (4000, 8000, True, True),
            (8000, 8000, True, True),
            (4096, 4096, True, False),
            (2048, 2048, True, False),
        ]
        for incoming, final, enabled, applied in cases:
            with self.subTest(incoming=incoming):
                extra = {} if incoming is None else {"max_tokens": incoming}
                prepared = build_gemini_request(
                    body(self.messages, **extra), [MODEL],
                    immersive=True, length_strategy="user_tail_v1",
                    output_budget_tokens=8000,
                )
                self.assertEqual(prepared.max_output_tokens, final)
                self.assertEqual(prepared.client_max_output_tokens, incoming)
                self.assertIs(prepared.output_budget_enabled, enabled)
                self.assertIs(prepared.output_budget_applied, applied)
        # max_completion_tokens is treated as the effective client limit.
        prepared = build_gemini_request(
            body(self.messages, max_completion_tokens=4000), [MODEL],
            immersive=True, length_strategy="user_tail_v1",
            output_budget_tokens=8000,
        )
        self.assertEqual((prepared.client_max_output_tokens, prepared.max_output_tokens), (4000, 8000))

    def test_budget_disabled_outside_user_tail_or_when_null(self):
        for kwargs in (
            {},
            {"length_strategy": "legacy", "output_budget_tokens": 8000},
            {"length_strategy": "beats_v1", "output_budget_tokens": 8000},
            {"length_strategy": "user_tail_v1", "output_budget_tokens": None},
        ):
            with self.subTest(kwargs=kwargs):
                prepared = build_gemini_request(
                    body(self.messages, max_tokens=4000), [MODEL],
                    immersive=True, **kwargs,
                )
                self.assertEqual(prepared.max_output_tokens, 4000)
                self.assertFalse(prepared.output_budget_enabled)
        off = build_gemini_request(
            body(self.messages, max_tokens=4000), [MODEL],
            immersive=False, length_strategy="user_tail_v1", output_budget_tokens=8000,
        )
        self.assertEqual(off.max_output_tokens, 4000)
        self.assertFalse(off.output_budget_enabled)

    def test_conflicting_and_invalid_limits_still_rejected(self):
        with self.assertRaises(RequestValidationError) as caught:
            build_gemini_request(
                body(self.messages, max_tokens=4000, max_completion_tokens=4000),
                [MODEL], immersive=True, length_strategy="user_tail_v1", output_budget_tokens=8000,
            )
        self.assertEqual(caught.exception.code, "conflicting_token_limits")
        for value in (True, "8000", 0, 4000, 8001):
            with self.subTest(value=value):
                with self.assertRaises(RequestValidationError):
                    build_gemini_request(
                        body(self.messages), [MODEL], immersive=True,
                        length_strategy="user_tail_v1", output_budget_tokens=value,
                    )

    def test_budget_without_input_adds_field(self):
        prepared = build_gemini_request(
            body(self.messages), [MODEL], immersive=True,
            length_strategy="user_tail_v1", output_budget_tokens=8000,
        )
        self.assertEqual(prepared.payload["generationConfig"]["maxOutputTokens"], 8000)

    def test_cleanup_exception_falls_back_but_keeps_tail_and_budget(self):
        messages = [{"role": "system", "content": "系统"}]
        for index in range(4):
            messages.append({"role": "assistant", "content": BLOCK_X})
            messages.append({"role": "user", "content": f"用户{index}"})
        no_cleanup = build_gemini_request(
            body(messages, max_tokens=4000), [MODEL],
            immersive=True, length_strategy="user_tail_v1",
            output_budget_tokens=8000, history_cleanup="off",
        )
        with patch("gemini_bridge.adapter.cleanup_history", side_effect=RuntimeError("boom")):
            prepared = build_gemini_request(
                body(messages, max_tokens=4000), [MODEL],
                immersive=True, length_strategy="user_tail_v1",
                output_budget_tokens=8000, history_cleanup="dedupe_v1",
            )
        self.assertEqual(prepared.cleanup_result, "aborted")
        self.assertEqual(prepared.cleanup_removed_blocks, 0)
        self.assertEqual(prepared.max_output_tokens, 8000)
        self.assertEqual(prepared.prompt_injections, 1)
        self.assertEqual(prepared.payload["contents"], no_cleanup.payload["contents"])
        self.assertEqual(
            prepared.payload["contents"][-1]["parts"][0]["text"],
            "用户3\n\n" + USER_TAIL_V1_PROMPT,
        )


class Alpha10CleanupTests(unittest.TestCase):
    def _entries(self, blocks: list[str]):
        entries = [("system", "系统")]
        for index, block in enumerate(blocks):
            entries.append(("assistant", block))
            entries.append(("user", f"用户{index}"))
        return entries

    def test_minimum_examples(self):
        cases = [
            ([BLOCK_X, BLOCK_X], 0),
            ([BLOCK_X, BLOCK_X, BLOCK_X, BLOCK_X], 2),
            ([BLOCK_X, BLOCK_X, BLOCK_Y, BLOCK_Y], 1),
            ([BLOCK_X, BLOCK_Y, BLOCK_X, BLOCK_Y], 0),
            ([BLOCK_X, "半截", BLOCK_X, BLOCK_Y], 0),
            ([BLOCK_X, "正文\n\n【本局记录】\n" + BLOCK_X, BLOCK_X, BLOCK_Y], 0),
            ([BODY_X + TAIL_X, BODY_X + TAIL_Y], 0),
        ]
        for blocks, expected_removed in cases:
            with self.subTest(blocks=blocks):
                entries = self._entries(blocks)
                outcome = cleanup_history(entries, "dedupe_v1")
                self.assertEqual(outcome.removed_blocks, expected_removed)
                self.assertEqual(len(outcome.contents), len(entries))
                if expected_removed == 0:
                    self.assertEqual(outcome.contents, tuple(content for _r, content in entries))
                else:
                    self.assertEqual(outcome.result, "cleaned")
                    self.assertEqual(outcome.contents[1], BODY_X)
                    self.assertTrue(outcome.contents[-2].startswith(BODY_X) or outcome.contents[-2].startswith(BODY_Y))
        subject = cleanup_history(self._entries([BLOCK_X, BLOCK_X, BLOCK_X, BLOCK_X]), "dedupe_v1")
        self.assertEqual(subject.contents[1], BODY_X)
        self.assertEqual(subject.contents[3], BODY_X)
        self.assertEqual(subject.contents[5], BLOCK_X)
        self.assertEqual(subject.contents[7], BLOCK_X)
        self.assertEqual(subject.saved_chars, len(TAIL_X) * 2)

    def test_bare_fence_and_crlf_are_accepted_but_other_language_is_not(self):
        bare = (
            "正文\n\n```\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n"
            "身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n【景】大厅·第1日·夜\n```"
        )
        outcome = cleanup_history(self._entries([bare, bare, bare, bare]), "dedupe_v1")
        self.assertEqual(outcome.removed_blocks, 2)
        crlf = (BODY_X + TAIL_X).replace("\n", "\r\n")
        outcome = cleanup_history(self._entries([crlf, crlf, crlf, crlf]), "dedupe_v1")
        self.assertEqual(outcome.removed_blocks, 2)
        other = bare.replace("```\n", "```json\n", 1)
        outcome = cleanup_history(self._entries([other, other, other, other]), "dedupe_v1")
        self.assertEqual(outcome.removed_blocks, 0)

    def test_protection_boundaries(self):
        invalid_blocks = [
            "正文\n\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n【景】大厅",
            "正文\n\n```text\n【景】大厅\n```",
            "正文\n\n```text\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n```",
            "正文\n\n```text\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n【景】大厅\n陌生行\n```",
            "正文\n\n```text\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n```",
            "正文\n\n```text\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n【景】大厅\n```trailing",
            "正文\n\n```text\n【状态·甲】疼痛 无｜服从 无｜恐惧 无\n身:正常｜衣:外套｜规:无｜欠:无｜心:「好」\n【景】大厅\n```\n【阶段存档】",
        ]
        for invalid in invalid_blocks:
            with self.subTest(invalid=invalid[:40]):
                entries = self._entries([BLOCK_X, invalid, BLOCK_X, BLOCK_Y])
                outcome = cleanup_history(entries, "dedupe_v1")
                self.assertEqual(outcome.removed_blocks, 0)
                self.assertEqual(outcome.contents, tuple(content for _r, content in entries))

    def test_exact_comparison_and_whitespace(self):
        same_but_trailing = BLOCK_X + " "
        outcome = cleanup_history(self._entries([BLOCK_X, same_but_trailing, BLOCK_X, BLOCK_X]), "dedupe_v1")
        self.assertEqual(outcome.removed_blocks, 0)
        changed = BLOCK_X.replace("疼痛 无", "疼痛 有")
        outcome = cleanup_history(self._entries([BLOCK_X, changed, BLOCK_X, BLOCK_X]), "dedupe_v1")
        self.assertEqual(outcome.removed_blocks, 0)

    def test_off_and_unknown_modes_are_noops(self):
        entries = self._entries([BLOCK_X, BLOCK_X, BLOCK_X, BLOCK_X])
        off = cleanup_history(entries, "off")
        self.assertEqual(off.result, "off")
        self.assertEqual(off.contents, tuple(content for _r, content in entries))
        unknown = cleanup_history(entries, "bad")
        self.assertEqual(unknown.result, "aborted")
        self.assertEqual(unknown.contents, tuple(content for _r, content in entries))

    def test_cleanup_and_budget_only_take_effect_in_user_tail_mode(self):
        messages = []
        for index in range(4):
            messages.append({"role": "assistant", "content": BLOCK_X})
            messages.append({"role": "user", "content": f"用户{index}"})
        base_messages = [{"role": "system", "content": "系统"}, *messages]
        legacy = build_gemini_request(
            body(base_messages, max_tokens=4000), [MODEL],
            immersive=True, length_strategy="legacy",
            output_budget_tokens=8000, history_cleanup="dedupe_v1",
        )
        self.assertEqual(legacy.cleanup_result, "off")
        self.assertEqual(legacy.cleanup_removed_blocks, 0)
        self.assertFalse(legacy.output_budget_enabled)
        self.assertEqual(legacy.max_output_tokens, 4000)
        legacy_text = "".join(
            part["text"]
            for content in legacy.payload["contents"]
            for part in content["parts"]
        )
        self.assertEqual(legacy_text.count(TAIL_X), 4)
        tail_only = build_gemini_request(
            body(base_messages, max_tokens=4000), [MODEL],
            immersive=True, length_strategy="user_tail_v1",
            output_budget_tokens=None, history_cleanup="dedupe_v1",
        )
        self.assertEqual(tail_only.cleanup_result, "cleaned")
        self.assertEqual(tail_only.cleanup_removed_blocks, 2)
        self.assertFalse(tail_only.output_budget_enabled)
        self.assertEqual(tail_only.max_output_tokens, 4000)
        budget_only = build_gemini_request(
            body(base_messages, max_tokens=4000), [MODEL],
            immersive=True, length_strategy="user_tail_v1",
            output_budget_tokens=8000, history_cleanup="off",
        )
        self.assertEqual(budget_only.cleanup_result, "off")
        self.assertEqual(budget_only.max_output_tokens, 8000)

    def test_long_history_is_linear_enough(self):
        entries = self._entries([BLOCK_X] * 800)
        started = time.perf_counter()
        outcome = cleanup_history(entries, "dedupe_v1")
        elapsed = time.perf_counter() - started
        self.assertEqual(outcome.removed_blocks, 798)
        self.assertLess(elapsed, 5.0)


class Alpha10MetricValidationTests(unittest.TestCase):
    def test_new_safe_fields(self):
        self.assertEqual(_safe_extra("length_mode", "user_tail_v1"), "user_tail_v1")
        self.assertEqual(_safe_extra("client_max_output_tokens", 4000), 4000)
        self.assertIsNone(_safe_extra("client_max_output_tokens", 0))
        self.assertIs(_safe_extra("output_budget_enabled", True), True)
        self.assertIs(_safe_extra("output_budget_applied", "yes"), False)
        self.assertEqual(_safe_extra("history_cleanup", "dedupe_v1"), "dedupe_v1")
        self.assertEqual(_safe_extra("history_cleanup", "bad"), "unknown")
        self.assertEqual(_safe_extra("cleanup_removed_blocks", 2), 2)
        self.assertEqual(_safe_extra("cleanup_saved_chars", 68), 68)
        self.assertEqual(_safe_extra("cleanup_result", "cleaned"), "cleaned")
        self.assertEqual(_safe_extra("cleanup_result", "bad"), "unknown")
        self.assertEqual(_safe_extra("prompt_skip_reason", "last_assistant"), "last_assistant")
        self.assertIsNone(_safe_extra("prompt_skip_reason", "bad"))


class Alpha10IntegrationTests(IntegrationBase):
    async def test_user_tail_budget_dedupe_payload_and_metrics(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        messages = [
            {"role": "system", "content": "系统"},
            {"role": "assistant", "content": BLOCK_X},
            {"role": "user", "content": "一"},
            {"role": "assistant", "content": BLOCK_X},
            {"role": "user", "content": "二"},
            {"role": "assistant", "content": BLOCK_X},
            {"role": "user", "content": "三"},
            {"role": "assistant", "content": BLOCK_X},
            {"role": "user", "content": "继续"},
        ]
        self.counter += 1
        config = make_config(self.dir / f"alpha10-{self.counter}", mock.url, limits=base_limits())
        config = replace(
            config,
            roleplay=RoleplayConfig(
                immersive=True,
                length_strategy="user_tail_v1",
                output_budget_tokens=8000,
                history_cleanup="dedupe_v1",
            ),
        )
        harness = BridgeHarness(config)
        await harness.start()
        self._cleanup.append(harness)
        original = deepcopy(messages)
        request = body(messages, max_tokens=4000)
        status, result, _ = await self.post_sse(harness, request)
        self.assertEqual(status, 200)
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(messages, original)
        self.assertEqual(len(mock.calls), 1)
        upstream = mock.calls[0]["body"]
        self.assertEqual(upstream["generationConfig"]["maxOutputTokens"], 8000)
        self.assertEqual(upstream["systemInstruction"]["parts"][0]["text"], "系统")
        self.assertEqual(upstream["contents"][-1]["parts"][0]["text"], "继续\n\n" + USER_TAIL_V1_PROMPT)
        rows = await harness.read_metrics()
        request_row = [r for r in rows if r["event"] == "request"][-1]
        attempt_row = [r for r in rows if r["event"] == "attempt"][-1]
        for row in (request_row, attempt_row):
            self.assertEqual(row["length_mode"], "user_tail_v1")
            self.assertEqual(row["max_output_tokens"], 8000)
            self.assertEqual(row["client_max_output_tokens"], 4000)
            self.assertIs(row["output_budget_enabled"], True)
            self.assertIs(row["output_budget_applied"], True)
            self.assertEqual(row["history_cleanup"], "dedupe_v1")
            self.assertEqual(row["cleanup_removed_blocks"], 2)
            self.assertEqual(row["cleanup_saved_chars"], len(TAIL_X) * 2)
            self.assertEqual(row["cleanup_result"], "cleaned")
            self.assertIsNone(row["prompt_skip_reason"])
            self.assertEqual(row["prompt_injections"], 1)
        self.assertEqual(request_row["input_chars"], sum(len(m["content"]) for m in original))
        self.assertEqual(request_row["message_count"], len(original))
        self.assertNotIn("正文X", json.dumps(rows, ensure_ascii=False))

    async def test_trailing_system_mock_upstream_receives_tail_prompt(self):
        async def handler(request: web.Request, body: dict, mock: MockUpstream):
            return web.Response(
                body=sse_bytes(content_event("ok")) + sse_bytes(finish_event("STOP")),
                content_type="text/event-stream",
            )

        mock = await self.start_mock(handler)
        messages = [
            {"role": "system", "content": "s0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "system", "content": "s1"},
        ]
        self.counter += 1
        config = make_config(
            self.dir / f"alpha10-trailing-system-{self.counter}",
            mock.url,
            limits=base_limits(),
        )
        config = replace(
            config,
            roleplay=RoleplayConfig(
                immersive=True,
                length_strategy="user_tail_v1",
                output_budget_tokens=8000,
                history_cleanup="off",
            ),
        )
        harness = BridgeHarness(config)
        await harness.start()
        self._cleanup.append(harness)

        status, result, _events = await self.post_sse(harness, body(messages, max_tokens=4000))
        self.assertEqual(status, 200)
        self.assertEqual(result["finish_reasons"], ["stop"])
        self.assertEqual(len(mock.calls), 1)
        upstream = mock.calls[0]["body"]
        self.assertEqual(
            upstream["systemInstruction"]["parts"][0]["text"],
            "s0\n\ns1",
        )
        self.assertEqual(
            [turn["role"] for turn in upstream["contents"]],
            ["user", "model", "user"],
        )
        self.assertEqual(
            upstream["contents"][-1]["parts"][0]["text"],
            "u2\n\n" + USER_TAIL_V1_PROMPT,
        )
        self.assertEqual(upstream["generationConfig"]["maxOutputTokens"], 8000)
        rows = await harness.read_metrics()
        request_row = [r for r in rows if r["event"] == "request"][-1]
        attempt_row = [r for r in rows if r["event"] == "attempt"][-1]
        for row in (request_row, attempt_row):
            self.assertEqual(row["length_mode"], "user_tail_v1")
            self.assertEqual(row["prompt_injections"], 1)
            self.assertIsNone(row["prompt_skip_reason"])
            self.assertIs(row["output_budget_applied"], True)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
import unittest

from gemini_bridge.adapter import (
    RequestValidationError,
    build_gemini_request,
    parse_gemini_event,
)
from tests.helpers import MODEL


def body(**changes):
    value = {
        "model": MODEL,
        "stream": True,
        "messages": [
            {"role": "system", "content": "系统说明一\n系统说明二"},
            {"role": "user", "content": "第一句\n换行"},
            {"role": "assistant", "content": "回答"},
            {"role": "user", "content": "继续"},
        ],
    }
    value.update(changes)
    return value


class AdapterRequestTests(unittest.TestCase):
    def test_system_multi_turn_roles_and_newlines(self):
        prepared = build_gemini_request(body(), [MODEL])
        payload = prepared.payload
        self.assertEqual(
            payload["systemInstruction"], {"parts": [{"text": "系统说明一\n系统说明二"}]}
        )
        self.assertEqual(
            payload["contents"],
            [
                {"role": "user", "parts": [{"text": "第一句\n换行"}]},
                {"role": "model", "parts": [{"text": "回答"}]},
                {"role": "user", "parts": [{"text": "继续"}]},
            ],
        )
        self.assertEqual(prepared.message_count, 4)
        self.assertEqual(prepared.system_message_count, 1)

    def test_consecutive_same_role_messages_keep_order(self):
        prepared = build_gemini_request(
            body(
                messages=[
                    {"role": "system", "content": "a"},
                    {"role": "system", "content": "b"},
                    {"role": "user", "content": "u1"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "m1"},
                    {"role": "assistant", "content": "m2"},
                ]
            ),
            [MODEL],
        )
        self.assertEqual(
            prepared.payload["systemInstruction"], {"parts": [{"text": "a\n\nb"}]}
        )
        self.assertEqual(
            prepared.payload["contents"],
            [
                {"role": "user", "parts": [{"text": "u1\n\nu2"}]},
                {"role": "model", "parts": [{"text": "m1\n\nm2"}]},
                {"role": "user", "parts": [{"text": "请继续。"}]},
            ],
        )

    def test_trailing_assistant_gets_continuation_user_turn(self):
        prepared = build_gemini_request(
            body(
                messages=[
                    {"role": "system", "content": "系统"},
                    {"role": "user", "content": "问"},
                    {"role": "assistant", "content": "开头"},
                ]
            ),
            [MODEL],
        )
        self.assertEqual(
            prepared.payload["contents"],
            [
                {"role": "user", "parts": [{"text": "问"}]},
                {"role": "model", "parts": [{"text": "开头"}]},
                {"role": "user", "parts": [{"text": "请继续。"}]},
            ],
        )

    def test_sampling_parameters_map_without_rewriting_values(self):
        prepared = build_gemini_request(
            body(
                temperature=0.7,
                top_p=0.9,
                top_k=40,
                max_tokens=123,
                presence_penalty=0.1,
                frequency_penalty=0.2,
                stop=["END", "停"],
                seed=42,
            ),
            [MODEL],
        )
        self.assertEqual(
            prepared.payload["generationConfig"],
            {
                "temperature": 0.7,
                "topP": 0.9,
                "topK": 40,
                "maxOutputTokens": 123,
                "presencePenalty": 0.1,
                "frequencyPenalty": 0.2,
                "stopSequences": ["END", "停"],
                "seed": 42,
            },
        )

    def test_unsupported_inputs_are_explicit(self):
        cases = [
            ("functions", body(functions=[])),
            ("response_format", body(response_format={"type": "json_object"})),
            ("nonstream", body(stream=False)),
            ("stream missing", {k: v for k, v in body().items() if k != "stream"}),
            (
                "named message",
                body(messages=[{"role": "user", "content": "u", "name": "n"}]),
            ),
            ("unknown role", body(messages=[{"role": "tool", "content": "u"}])),
            ("empty message", body(messages=[{"role": "user", "content": ""}])),
            ("conflict tokens", body(max_tokens=1, max_completion_tokens=2)),
            ("too many stops", body(stop=["a", "b", "c", "d", "e", "f"])),
        ]
        for name, request in cases:
            with self.subTest(name=name):
                with self.assertRaises(RequestValidationError):
                    build_gemini_request(request, [MODEL])

    def test_ignored_fields_and_text_parts(self):
        prepared = build_gemini_request(
            body(
                store=False,
                stream_options={"include_usage": True},
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "sample_capability", "parameters": {}},
                    }
                ],
                tool_choice="auto",
                messages=[
                    {"role": "system", "content": "系统"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "第一段"},
                            {"type": "text", "text": "第二段"},
                        ],
                    },
                ],
            ),
            [MODEL],
        )
        self.assertEqual(
            prepared.payload["contents"],
            [{"role": "user", "parts": [{"text": "第一段\n\n第二段"}]}],
        )
        for ignored in ("store", "stream_options", "tools", "tool_choice"):
            self.assertNotIn(ignored, prepared.payload)

    def test_non_text_content_parts_are_rejected(self):
        cases = [
            ("image", [{"type": "image_url", "image_url": {"url": "data:x"}}]),
            ("bad part", [{"type": "text"}]),
            ("empty parts", []),
            ("extra part field", [{"type": "text", "text": "u", "cache_control": {}}]),
        ]
        for name, content in cases:
            with self.subTest(name=name):
                request = body(messages=[{"role": "user", "content": content}])
                with self.assertRaises(RequestValidationError):
                    build_gemini_request(request, [MODEL])

    def test_observed_tavern_shape_six_leading_systems(self):
        # Actual 2026-12-22 Tavern probe: 6 leading system messages, then
        # assistant/user turns, stream=true, and the eight observed top-level
        # fields (no tools, stop or seed).
        messages = [
            {"role": "system", "content": f"system-{i}"} for i in range(6)
        ] + [
            {"role": "assistant", "content": "greeting"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        prepared = build_gemini_request(
            {
                "model": MODEL,
                "stream": True,
                "frequency_penalty": 0,
                "max_tokens": 2048,
                "presence_penalty": 0,
                "temperature": 1,
                "top_p": 1,
                "messages": messages,
            },
            [MODEL],
        )
        self.assertEqual(
            prepared.payload["systemInstruction"],
            {"parts": [{"text": "\n\n".join(f"system-{i}" for i in range(6))}]},
        )
        self.assertEqual(
            [turn["role"] for turn in prepared.payload["contents"]],
            ["model", "user", "model", "user"],
        )
        self.assertNotIn("tools", prepared.payload)
        self.assertEqual(prepared.payload["generationConfig"]["maxOutputTokens"], 2048)

    def test_example_system_labels_are_serialized_in_place(self):
        messages = [
            {"role": "system", "content": "保留原说明"},
            {"role": "system", "name": "example_user", "content": "门外是谁？"},
            {
                "role": "system",
                "name": "example_assistant",
                "content": "苏瑶说：“是巡逻队。”",
            },
            {"role": "system", "content": "保留后续说明"},
            {"role": "user", "content": "继续"},
        ]
        original = copy.deepcopy(messages)
        prepared = build_gemini_request(
            body(messages=messages),
            [MODEL],
        )
        self.assertEqual(messages, original)
        self.assertEqual(
            prepared.payload["systemInstruction"],
            {
                "parts": [
                    {
                        "text": (
                            "保留原说明\n\n"
                            "[示例输入]\n门外是谁？\n\n"
                            "[示例回复]\n苏瑶说：“是巡逻队。”\n\n"
                            "保留后续说明"
                        )
                    }
                ]
            },
        )
        self.assertEqual(
            prepared.payload["contents"],
            [{"role": "user", "parts": [{"text": "继续"}]}],
        )

    def test_example_system_marker_boundaries(self):
        cases = [
            (
                "assistant only",
                [
                    {"role": "system", "content": "a"},
                    {"role": "system", "name": "example_assistant", "content": "r"},
                    {"role": "user", "content": "u"},
                ],
                "a\n\n[示例回复]\nr",
                ["user"],
            ),
            (
                "consecutive same side and reversed order",
                [
                    {"role": "system", "content": "s"},
                    {"role": "system", "name": "example_user", "content": "u1"},
                    {"role": "system", "name": "example_user", "content": "u2"},
                    {"role": "system", "name": "example_assistant", "content": "a1"},
                    {"role": "system", "content": "t"},
                    {"role": "assistant", "content": "真实回复"},
                    {"role": "user", "content": "真实输入"},
                    {"role": "assistant", "content": "真实再回复"},
                    {"role": "user", "content": "真实再输入"},
                ],
                (
                    "s\n\n[示例输入]\nu1\n\n[示例输入]\nu2\n\n"
                    "[示例回复]\na1\n\nt"
                ),
                ["model", "user", "model", "user"],
            ),
            (
                "reversed example order",
                [
                    {"role": "system", "content": "s"},
                    {"role": "system", "name": "example_assistant", "content": "a1"},
                    {"role": "system", "name": "example_user", "content": "u1"},
                    {"role": "user", "content": "u"},
                ],
                "s\n\n[示例回复]\na1\n\n[示例输入]\nu1",
                ["user"],
            ),
            (
                "whitespace multiline and group-like names",
                [
                    {"role": "system", "content": "before"},
                    {
                        "role": "system",
                        "name": "example_user",
                        "content": "  张三: 你好\n    李四: 再见  ",
                    },
                    {"role": "system", "content": "after"},
                    {"role": "user", "content": "继续"},
                ],
                "before\n\n[示例输入]\n  张三: 你好\n    李四: 再见  \n\nafter",
                ["user"],
            ),
        ]
        for label, messages, expected_system, expected_roles in cases:
            with self.subTest(label=label):
                prepared = build_gemini_request(
                    body(messages=messages),
                    [MODEL],
                )
                self.assertEqual(
                    prepared.payload["systemInstruction"],
                    {"parts": [{"text": expected_system}]},
                )
                self.assertEqual(
                    [turn["role"] for turn in prepared.payload["contents"]],
                    expected_roles,
                )

    def test_example_system_name_validation(self):
        cases = [
            (
                "explicit null",
                [
                    {"role": "system", "content": "s", "name": None},
                    {"role": "user", "content": "u"},
                ],
                "invalid_message_name",
            ),
            (
                "empty string",
                [
                    {"role": "system", "content": "s", "name": ""},
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_name",
            ),
            (
                "non string",
                [
                    {"role": "system", "content": "s", "name": 7},
                    {"role": "user", "content": "u"},
                ],
                "invalid_message_name",
            ),
            (
                "unknown marker",
                [
                    {"role": "system", "content": "s", "name": "example_other"},
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_name",
            ),
            (
                "case mismatch",
                [
                    {"role": "system", "content": "s", "name": "Example_User"},
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_name",
            ),
            (
                "whitespace mismatch",
                [
                    {"role": "system", "content": "s", "name": "example_user "},
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_name",
            ),
            (
                "user name",
                [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u", "name": "example_user"},
                ],
                "unsupported_message_field",
            ),
            (
                "assistant name",
                [
                    {"role": "system", "content": "s"},
                    {"role": "assistant", "content": "a", "name": "example_assistant"},
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_field",
            ),
            (
                "valid marker with unknown field",
                [
                    {
                        "role": "system",
                        "content": "s",
                        "name": "example_user",
                        "tool_calls": [],
                    },
                    {"role": "user", "content": "u"},
                ],
                "unsupported_message_field",
            ),
        ]
        for label, messages, expected_code in cases:
            with self.subTest(label=label):
                with self.assertRaises(RequestValidationError) as context:
                    build_gemini_request(body(messages=messages), [MODEL])
                self.assertEqual(context.exception.code, expected_code)

    def test_middle_system_is_merged_into_system_instruction(self):
        messages = [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "u2"},
            {"role": "system", "content": "late"},
            {"role": "user", "content": "u3"},
        ]
        prepared = build_gemini_request(body(messages=messages), [MODEL])
        system_text = prepared.payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("base", system_text)
        self.assertIn("late", system_text)
        self.assertEqual(
            [turn["role"] for turn in prepared.payload["contents"]],
            ["user", "model", "user"],
        )

    def test_unknown_model_is_not_rewritten(self):
        with self.assertRaises(RequestValidationError) as context:
            build_gemini_request(body(model="other-model"), [MODEL])
        self.assertEqual(context.exception.code, "unsupported_model")


class AdapterResponseTests(unittest.TestCase):
    def test_text_and_stop(self):
        events = parse_gemini_event(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "正文"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        )
        self.assertEqual([event.kind for event in events], ["text", "finish"])
        self.assertEqual(events[0].text, "正文")
        self.assertEqual(events[1].finish_reason, "stop")

    def test_thought_parts_are_not_visible_text(self):
        events = parse_gemini_event(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "内部思考", "thought": True},
                                {"text": "可见正文"},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        )
        self.assertEqual(events[0].text, "可见正文")
        self.assertEqual(events[1].finish_reason, "stop")

    def test_finish_reason_mapping(self):
        for reason, mapped in [
            ("STOP", "stop"),
            ("MAX_TOKENS", "length"),
            ("SAFETY", "content_filter"),
            ("PROHIBITED_CONTENT", "content_filter"),
            ("OTHER", "other"),
            ("SOMETHING_NEW", "other"),
        ]:
            with self.subTest(reason=reason):
                events = parse_gemini_event({"candidates": [{"index": 0, "finishReason": reason}]})
                self.assertEqual(events[-1].kind, "finish")
                self.assertEqual(events[-1].finish_reason, mapped)

    def test_prompt_block_and_errors(self):
        blocked = parse_gemini_event({"promptFeedback": {"blockReason": "SAFETY"}})
        self.assertEqual(blocked[-1].finish_reason, "content_filter")
        error = parse_gemini_event(
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "secret"}}
        )
        self.assertEqual(error[0].kind, "error")
        self.assertEqual(error[0].error_status, 503)
        self.assertTrue(error[0].retryable_503)
        self.assertNotIn("secret", repr(error[0]))

    def test_tool_parts_are_not_forwarded_as_text(self):
        events = parse_gemini_event(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "x", "args": {}}}],
                        },
                    }
                ]
            }
        )
        self.assertEqual(events[0].kind, "error")
        self.assertEqual(events[0].error_code, "unsupported_response_part")


if __name__ == "__main__":
    unittest.main()

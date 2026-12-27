from __future__ import annotations

import unittest
from unittest import mock

from gemini_bridge.stage import StageObserver


class StageObserverTests(unittest.TestCase):
    def feed_all(self, chunks):
        observer = StageObserver()
        for chunk in chunks:
            observer.feed(chunk)
        return observer

    def test_progression_and_written_chars(self):
        text = "前言\n【状态·苏瑶】\n身:伤\n【状态•林清妍】无碍\n【景】\n大厅"
        observer = StageObserver()
        for char in text:
            observer.feed(char)
        self.assertEqual(observer.last_stage, "SCENE_BODY")
        self.assertTrue(observer.seen_npc)
        self.assertTrue(observer.seen_scene)
        self.assertEqual(observer.written_chars, len(text))
        self.assertFalse(observer.partial_marker)

    def test_body_then_npc_header_then_npc_body(self):
        observer = self.feed_all(["正文", "\n【状态·苏瑶】"])
        self.assertEqual(observer.last_stage, "NPC_HEADER")
        self.assertTrue(observer.seen_npc)
        observer.feed("\n身: 疼痛")
        self.assertEqual(observer.last_stage, "NPC_BODY")

    def test_scene_header_needs_content_for_body(self):
        observer = self.feed_all(["【景】"])
        self.assertEqual(observer.last_stage, "SCENE_HEADER")
        observer.feed("   ")
        self.assertEqual(observer.last_stage, "SCENE_HEADER")
        observer.feed("大厅")
        self.assertEqual(observer.last_stage, "SCENE_BODY")

    def test_leading_whitespace_and_crlf(self):
        text = "  \t【状态·苏瑶】\r\n\t身:伤\r\n  【景】\r\n 大厅"
        observer = self.feed_all([text])
        self.assertEqual(observer.last_stage, "SCENE_BODY")
        self.assertTrue(observer.seen_npc)
        self.assertTrue(observer.seen_scene)

    def test_multiline_and_same_chunk_multiple_headers(self):
        observer = self.feed_all(["【状态·A】\n【状态•B】\n", "【状态·C】字段"])
        self.assertTrue(observer.seen_npc)
        self.assertEqual(observer.last_stage, "NPC_BODY")

    def test_partial_markers_keep_previous_stage(self):
        observer = self.feed_all(["正文\n", "【状"])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertTrue(observer.partial_marker)
        observer.feed("态·苏瑶】")
        self.assertEqual(observer.last_stage, "NPC_HEADER")
        self.assertFalse(observer.partial_marker)

        observer = self.feed_all(["正文\n", "【景"])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertTrue(observer.partial_marker)
        observer.feed("】")
        self.assertEqual(observer.last_stage, "SCENE_HEADER")

        observer = self.feed_all(["正文\n", "【"])
        self.assertTrue(observer.partial_marker)

    def test_candidate_too_long_or_invalid_falls_back(self):
        observer = self.feed_all(["正文\n", "【状态·" + "长" * 70])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertFalse(observer.partial_marker)
        observer = self.feed_all(["正文\n", "【其他】"])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertFalse(observer.partial_marker)

    def test_unclosed_candidate_at_newline_falls_back(self):
        observer = self.feed_all(["正文\n", "【状态·苏瑶\n"])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertFalse(observer.partial_marker)

    def test_command_in_middle_of_body_does_not_trigger(self):
        observer = self.feed_all(["他说【状态·苏瑶】只是引用\n", "也提到【景】"])
        self.assertEqual(observer.last_stage, "BODY")
        self.assertFalse(observer.seen_npc)
        self.assertFalse(observer.seen_scene)

    def test_fence_lines_do_not_count_as_state_content(self):
        observer = self.feed_all(["```text\n", "【状态·苏瑶】\n", "```text\n"])
        self.assertEqual(observer.last_stage, "NPC_HEADER")
        observer.feed("身:伤")
        self.assertEqual(observer.last_stage, "NPC_BODY")

    def test_state_lines_inside_fence_still_recognized(self):
        observer = self.feed_all(["```text\n【状态·苏瑶】\n身:伤\n```\n", "【景】大厅"])
        self.assertTrue(observer.seen_npc)
        self.assertTrue(observer.seen_scene)
        self.assertEqual(observer.last_stage, "SCENE_BODY")

    def test_observation_exception_becomes_unknown(self):
        observer = self.feed_all(["正文"])
        with mock.patch.object(StageObserver, "_char", side_effect=RuntimeError("boom")):
            observer.feed("继续")
        self.assertEqual(observer.last_stage, "UNKNOWN")
        self.assertFalse(observer.partial_marker)
        self.assertEqual(observer.written_chars, 4)
        self.assertIsNotNone(observer.last_write_at)


if __name__ == "__main__":
    unittest.main()

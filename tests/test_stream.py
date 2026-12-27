from __future__ import annotations

import json
import unittest

from gemini_bridge.stream import SSEParser


class SSEParserTests(unittest.TestCase):
    def test_split_utf8_and_crlf_across_chunks(self):
        event = json.dumps({"text": "中文正文"}, ensure_ascii=False)
        raw = ("data: " + event + "\r\n\r\n").encode("utf-8")
        parser = SSEParser()
        events = []
        # One byte at a time: splits Chinese UTF-8 and CRLF boundaries.
        for index in range(len(raw)):
            events.extend(parser.feed(raw[index : index + 1]))
        self.assertEqual(events, [event])

    def test_multiple_events_and_comments_in_same_chunk(self):
        parser = SSEParser()
        chunk = (
            b": heartbeat\n\n"
            b"data: one\n\n"
            b"data: two\n\n"
            b"data: three\n\n"
        )
        self.assertEqual(parser.feed(chunk), ["one", "two", "three"])

    def test_multiline_data_and_non_data_fields_are_joined(self):
        parser = SSEParser()
        events = parser.feed(
            b"event: message\nid: 1\nretry: 100\nda" + b"ta: first\n"
            b"data:second\n\n"
        )
        self.assertEqual(events, ["first\nsecond"])

    def test_comment_only_and_empty_event_do_not_dispatch(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b": keepalive\n\n"), [])
        self.assertEqual(parser.feed(b"\n\n"), [])

    def test_pending_event_at_eof_is_not_dispatched(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: {\"x\":1}\n\n"), ['{"x":1}'])
        self.assertEqual(parser.feed(b"data: {\"partial\":"), [])
        self.assertTrue(parser.has_pending_event)
        parser.finish()
        self.assertTrue(parser.has_pending_event)

    def test_bom_is_stripped_once(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b"\xef\xbb\xbfdata: x\n\n"), ["x"])

    def test_cr_only_events_and_cr_cr_terminator(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: one\r\r"), ["one"])
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: one\r"), [])
        self.assertEqual(parser.feed(b"\r"), ["one"])

    def test_crlf_split_after_cr_does_not_add_an_empty_line(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: one\r"), [])
        self.assertEqual(parser.feed(b"\n\r\n"), ["one"])

    def test_single_cr_terminal_remains_partial(self):
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: x\r"), [])
        parser.finish()
        self.assertTrue(parser.has_pending_event)


if __name__ == "__main__":
    unittest.main()

import asyncio

from aiohttp import web

from tests.helpers import base_limits, content_event, sse_bytes
from tests.test_integration import IntegrationBase, request_body


class PeakTests(IntegrationBase):
    async def run_sequence(self, responses):
        async def handler(request, body, mock):
            self.assertEqual(request.headers["Accept-Encoding"], "identity")
            status, data = responses[len(mock.calls) - 1]
            return web.Response(status=status, body=data, content_type="text/event-stream")

        mock = await self.start_mock(handler)
        bridge = await self.start_bridge(
            mock.url, limits=base_limits(retry_transient=1, auto_retry_503=1)
        )
        status, _, raw = await self.post_chat(bridge, request_body())
        return len(mock.calls), status, raw

    async def test_recover_before_text(self):
        for status in (200, 502, 503, 504):
            with self.subTest(status=status):
                calls, code, raw = await self.run_sequence([
                    (status, b""), (200, sse_bytes(content_event("你好", finish="STOP")))
                ])
                self.assertEqual((calls, code), (2, 200))
                self.assertEqual(raw.count("你好".encode()), 1)
                self.assertIn(b"[DONE]", raw)

    async def test_shared_retry_limit(self):
        calls, code, _ = await self.run_sequence([(502, b""), (503, b"")])
        self.assertEqual((calls, code), (2, 503))

    async def test_no_replay_after_text(self):
        calls, _, raw = await self.run_sequence([(200, sse_bytes(content_event("abc")))])
        self.assertEqual(calls, 1)
        self.assertIn(b"upstream_eof", raw)

    async def test_parallel_first_text_before_finish(self):
        both = asyncio.Event()
        release = asyncio.Event()

        async def handler(request, body, mock):
            if len(mock.calls) == 2:
                both.set()
            await both.wait()
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(sse_bytes(content_event("early")))
            await release.wait()
            await response.write(sse_bytes(content_event("end", finish="STOP")))
            return response

        mock = await self.start_mock(handler)
        bridge = await self.start_bridge(
            mock.url, limits=base_limits(max_concurrent_generation=2)
        )

        async def read_first():
            response = await self.client.post(
                self.chat_url(bridge), json=request_body(), headers=bridge.headers()
            )
            self.assertIn(b"early", await response.content.readline())
            return response

        try:
            replies = await asyncio.wait_for(asyncio.gather(read_first(), read_first()), 2)
        finally:
            release.set()
        for reply in replies:
            self.assertIn(b"[DONE]", await reply.read())

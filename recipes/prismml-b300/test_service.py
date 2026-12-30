import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

from serve import Request, Server


def fixture(slots=8):
    engine = Mock()
    engine.tok = SimpleNamespace(eos_id=9, encode=lambda x: [1] * len(x),
                                 decode=lambda ids: "".join(map(str, ids)))
    engine.batch_prefill.return_value = 2
    engine.batch_prefill_quad.return_value = [2] * 4
    engine.batch_prefill_pair.return_value = [2] * 2
    engine.batch_step.side_effect = lambda t, s, p: [3] * len(t)
    engine.batch_step_with_logits.side_effect = lambda t, s, p: ([3]*len(t), np.zeros((len(t), 10)))
    sampler = Mock()
    sampler.draw.side_effect = lambda rows, jobs: [4] * len(jobs)
    return Server(engine, sampler, 10, slots)


class Batches(unittest.TestCase):
    def test_ragged_mixed_reuse(self):
        server = fixture()
        jobs = [Request(dict(prompt=[1]*n, max_tokens=2, temperature=float(i == 6)),
                        server.engine.tok, False, 10)
                for i, n in enumerate([128]*4 + [256, 256, 257, 1])]
        server.pending.extend(jobs)
        for _ in range(4):
            server.step()
        server.engine.batch_prefill_quad.assert_called_once()
        self.assertEqual(server.engine.batch_prefill_pair.call_count, 2)
        self.assertEqual([j.output for j in jobs], [[2, 3]] * 6 + [[4, 4], [2, 3]])
        self.assertEqual(sorted(server.free), list(range(8)))

    def test_cancel_and_reuse(self):
        server = fixture(1)
        a, b = [Request(dict(prompt="abc", max_tokens=1), server.engine.tok, False, 10)
                for _ in range(2)]
        a.cancelled = True
        server.pending.extend([a, b])
        server.step()
        self.assertEqual(a.output, [])
        self.assertEqual(b.output, [2])
        self.assertEqual(server.free, [0])


class HTTP(AioHTTPTestCase):
    async def get_application(self):
        self.server_impl = fixture()
        return self.server_impl.app()

    async def test_chat(self):
        data = dict(messages=[dict(role="user", content="hi")], max_tokens=2)
        async with self.client.post("/v1/chat/completions", json=data) as r:
            self.assertEqual((await r.json())["choices"][0]["message"]["content"], "23")

    async def test_stream(self):
        async with self.client.post("/v1/completions", json=dict(prompt=[1], stream=True, max_tokens=2)) as r:
            body = await r.text()
            self.assertIn('"text": "2"', body)
            self.assertIn('"text": "3"', body)
            self.assertTrue(body.endswith("data: [DONE]\n\n"))

    async def test_eos(self):
        self.server_impl.engine.batch_prefill.return_value = 9
        async with self.client.post("/v1/completions", json=dict(prompt="hello")) as r:
            self.assertEqual((await r.json())["choices"][0]["finish_reason"], "stop")

    async def test_validation(self):
        for data in (dict(prompt=[10]), dict(prompt="x", max_tokens=4096),
                     dict(prompt="x", top_p=-1), dict(prompt="x", stream="false")):
            async with self.client.post("/v1/completions", json=data) as r:
                self.assertEqual(r.status, 400)

    async def test_failure(self):
        self.server_impl.engine.batch_prefill.side_effect = RuntimeError("fixture")
        with self.assertLogs(level="ERROR"):
            async with self.client.post("/v1/completions", json=dict(prompt="x")) as r:
                self.assertEqual(r.status, 503)
        async with self.client.get("/health") as r:
            self.assertEqual(r.status, 503)

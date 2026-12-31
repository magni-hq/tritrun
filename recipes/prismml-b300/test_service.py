import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

from serve import READS, Request, Server


def fixture(slots=8, mode="exact"):
    engine = Mock()
    engine.tok = SimpleNamespace(eos_id=9, encode=lambda x: [1] * len(x),
                                 decode=lambda ids: "".join(map(str, ids)))
    engine.batch_prefill.return_value = 2
    engine.batch_prefill_quad.return_value = [2] * 4
    engine.batch_prefill_pair.return_value = [2] * 2
    engine.batch_step.side_effect = lambda t, s, p: [3] * len(t)
    engine.batch_step_with_logits.side_effect = lambda t, s, p, rows: [3] * len(t)
    engine.prompt_heads.side_effect = lambda prompts, slots, pos, rows: [2] * len(slots)
    sampler = Mock()
    sampler.draw.side_effect = lambda rows, jobs: [4] * len(jobs)
    return Server(engine, sampler, 10, slots, mode)


class Batches(unittest.TestCase):
    def test_ragged_mixed_reuse(self):
        for mode in ("exact", "paired", "quad"):
            server = fixture(mode=mode)
            jobs = [Request(dict(prompt=[1]*n, max_tokens=2, temperature=float(i == 6)),
                            server.engine.tok, False, 10)
                    for i, n in enumerate([128]*4 + [256, 256, 257, 1])]
            server.pending.extend(jobs)
            for _ in range(4):
                server.step()
            self.assertEqual([j.output for j in jobs], [[2, 3]] * 6 + [[4, 4], [2, 3]])
            self.assertEqual(sorted(server.free), list(range(8)))

    def test_forced_slot_reset_and_end_tokens(self):
        server = fixture(1)
        tok = server.engine.tok
        tok.eog_ids = (8, 9)
        for flag in (True, False):
            job = Request(dict(prompt=[1], ignore_eos=flag, max_tokens=1), tok, False, 10)
            server.pending.append(job)
            server.step()
            server.engine.force_length.assert_called_with(0, flag)
        natural = Request(dict(prompt=[1]), tok, False, 10)
        natural.emit(8, 9)
        self.assertEqual((natural.reason, natural.output), ("stop", []))
        forced = Request(dict(prompt=[1], ignore_eos=True), tok, False, 10)
        with self.assertRaises(RuntimeError):
            forced.emit(8, 9)

    def test_sampled_prompt_heads(self):
        for width in (1,2,4):
            server = fixture(width, "quad")
            jobs = [Request(dict(prompt=[1]*128, temperature=float(i%2==0), max_tokens=1),
                            server.engine.tok, False, 10) for i in range(width)]
            server.pending.extend(jobs)
            server.step()
            server.engine.prompt_heads.assert_called_once()
            server.engine.batch_step_with_logits.assert_not_called()
            self.assertEqual([j.output for j in jobs], [[4],[2],[4],[2]][:width])
            self.assertIs(server.engine.prompt_heads.call_args.args[3], server.sampler.rows)
            rows, sampled = server.sampler.draw.call_args.args
            self.assertEqual(rows, list(range(width))[::2])
            self.assertEqual(sampled, jobs[::2])

    def test_burst_answers_one_after_another(self):
        server = fixture(9)
        tok = server.engine.tok
        crowd = [Request(dict(prompt=[1]*128*READS, max_tokens=99), tok, False, 10) for _ in range(8)]
        server.pending.extend(crowd)
        for done in (1, 2, 3):
            server.step()
            self.assertEqual([bool(j.output) for j in crowd], [True]*done + [False]*(8-done))
        late = Request(dict(prompt=[1], max_tokens=1), tok, False, 10)
        server.pending.append(late)
        server.step()
        self.assertEqual(late.output, [2])
        for _ in range(5):
            server.step()
        written = [len(j.output) for j in crowd]
        self.assertEqual(written[:3], [9, 8, 7])
        self.assertEqual(written, sorted(written, reverse=True))
        self.assertTrue(all(written))

    def test_reads_bound_each_step(self):
        for mode in ("exact", "paired", "quad"):
            server = fixture(3 * READS, mode)
            engine = server.engine
            server.pending.extend(Request(dict(prompt=[1]*256, max_tokens=1), engine.tok, False, 10)
                                  for _ in range(3 * READS))
            for steps in range(1, 7):
                server.step()
                self.assertEqual(engine.batch_prefill.call_count + 2 * engine.batch_prefill_pair.call_count
                                 + 4 * engine.batch_prefill_quad.call_count, steps * READS)
            self.assertEqual(server.completed, 3 * READS)

    def test_long_prompt_is_never_starved(self):
        for mode in ("exact", "paired", "quad"):
            server = fixture(4 * READS, mode)
            tok = server.engine.tok
            long = Request(dict(prompt=[1]*1024, max_tokens=1), tok, False, 10)
            server.pending.append(long)
            for _ in range(8):
                self.assertFalse(long.output)
                server.pending.extend(Request(dict(prompt=[1], max_tokens=1), tok, False, 10) for _ in range(3 * READS))
                server.step()
            self.assertEqual(long.output, [2])

    def test_short_question_joins_between_reads(self):
        for mode in ("exact", "paired", "quad"):
            server = fixture(2, mode)
            tok = server.engine.tok
            long = Request(dict(prompt=[1]*4000, max_tokens=1), tok, False, 10)
            short = Request(dict(prompt=[1], max_tokens=1), tok, False, 10)
            server.pending.append(long)
            step = server.iter_step()
            next(step)
            server.pending.append(short)
            next(step)
            self.assertEqual((short.output, long.pos), ([2], 128))

    def test_pairs_only_at_the_same_position(self):
        server = fixture(3, "tiles")
        tok = server.engine.tok
        old = Request(dict(prompt=[1]*4000, max_tokens=1), tok, False, 10)
        server.pending.append(old)
        step = server.iter_step()
        next(step)
        new = [Request(dict(prompt=[1]*n, max_tokens=1), tok, False, 10) for n in (256, 384)]
        server.pending.extend(new)
        for _ in step:
            pass
        slots = [call.args[1:] for call in server.engine.batch_prefill_pair.call_args_list]
        self.assertEqual(slots, [([1, 2], 0, False), ([1, 2], 128, True)])
        self.assertEqual([j.output for j in new], [[2], [2]])
        self.assertEqual(old.pos, 128 * (READS - 5))

    def test_cancel_between_reads(self):
        server = fixture(2)
        a, b = [Request(dict(prompt=[1]*1024, max_tokens=1), server.engine.tok, False, 10) for _ in range(2)]
        server.pending.extend([a, b])
        step = server.iter_step()
        next(step)
        a.cancelled = True
        for _ in step:
            pass
        self.assertEqual((a.pos, b.pos), (128, 128 * (READS - 1)))
        self.assertEqual((len(server.free), server.completed), (1, 0))

    def test_end_token_first_is_not_read_again(self):
        server = fixture(2)
        server.engine.batch_prefill.return_value = 9
        jobs = [Request(dict(prompt=[1]), server.engine.tok, False, 10) for _ in range(2)]
        server.pending.extend(jobs)
        server.step()
        self.assertEqual(server.engine.batch_prefill.call_count, 2)
        self.assertEqual([(j.reason, j.output) for j in jobs], [("stop", [])] * 2)
        self.assertEqual(server.completed, 2)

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

    async def test_stream_usage(self):
        import json
        for endpoint, payload in [("completions", dict(prompt=[1])),
                                  ("chat/completions", dict(messages=[dict(role="user", content="x")]))]:
            payload.update(stream=True, stream_options=dict(include_usage=True), max_tokens=2)
            async with self.client.post("/v1/"+endpoint, json=payload) as response:
                frames = (await response.text()).strip().split("\n\n")
                self.assertEqual(frames[-1], "data: [DONE]")
                row = json.loads(frames[-2][6:])
                self.assertEqual(row["choices"], [])
                self.assertEqual(row["usage"]["completion_tokens"], 2)
                self.assertEqual(row["usage"]["total_tokens"], row["usage"]["prompt_tokens"]+2)

    async def test_stream_options_validation(self):
        for stream, opts in [(False, {}), (True, None), (True, {"include_usage": 1}), (True, {"x": True})]:
            async with self.client.post("/v1/completions", json=dict(prompt=[1], stream=stream, stream_options=opts)) as r:
                self.assertEqual(r.status, 400)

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

    async def test_drain(self):
        async with self.client.get("/ready") as r:
            self.assertTrue((await r.json())["ready"])
        async with self.client.post("/admin/drain") as r:
            self.assertEqual(await r.json(), dict(drained=True, inflight=0))
        async with self.client.get("/ready") as r:
            self.assertEqual(r.status, 503)
        async with self.client.post("/v1/completions", json=dict(prompt="hello")) as r:
            self.assertEqual(r.status, 503)

    async def test_blank_stream_fails_without_losing_diagnostics(self):
        from load_check import FIRST_ID, generate, summarize
        self.server_impl.engine.tok.decode = lambda ids: " " * len(ids)
        row = await generate(self.client, 1 - FIRST_ID, 1, 2)
        self.assertEqual(row["errors"], ["missing visible text"])
        self.assertEqual(row["finish"], "length")
        self.assertEqual(row["characters"], 2)
        self.assertIsNone(summarize([row], 1)["p99_first_text_s"])

    async def test_replacement_only_is_not_visible(self):
        from load_check import FIRST_ID, generate, summarize, has_visible_text
        self.assertFalse(has_visible_text(" \ufffd\n\ufffd"))
        self.assertTrue(has_visible_text("\ufffd中文"))
        self.server_impl.engine.tok.decode = lambda ids: "\ufffd" * len(ids)
        row = await generate(self.client, 1 - FIRST_ID, 1, 2)
        self.assertEqual(row["errors"], ["replacement-only output"])
        self.assertIsNone(row["first_text_s"])
        self.assertEqual(summarize([row], 1)["replacement_only"], 1)

    async def test_load_client_stream(self):
        from load_check import FIRST_ID, generate
        result = await generate(self.client, 1 - FIRST_ID, 1, 2)
        self.assertGreater(result["first_text_s"], 0)
        self.assertLessEqual(result["first_text_s"], result["elapsed_s"])

    async def test_draining_with_pending(self):
        import asyncio
        server = self.server_impl
        job = Request(dict(prompt="abc", max_tokens=3), server.engine.tok, False, 10)
        server.pending.append(job)
        task = asyncio.create_task(self.client.post("/admin/drain"))
        await asyncio.sleep(.01)
        self.assertFalse(task.done())
        server.wake.set()
        async with await task as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(job.output, [2, 3, 3])


class NativeProfiles(unittest.TestCase):
    def test_profiles_and_ragged_groups(self):
        for mode, width in (("stock", 1), ("exact", 1), ("paired", 2), ("tiles", 2), ("quad", 4)):
            base = fixture()
            server = Server(base.engine, base.sampler, 10, slots=7, mode=mode)
            jobs = [Request(dict(prompt=[1]*256, max_tokens=2), server.engine.tok, False, 10)
                    for _ in range(7)]
            server.pending.extend(jobs)
            for _ in range(3):
                server.step()
            self.assertEqual([job.output for job in jobs], [[2,3]]*7)
            self.assertEqual(base.engine.batch_prefill_quad.call_count, 2 if width == 4 else 0)
            self.assertEqual(base.engine.batch_prefill_pair.call_count, {1:0, 2:6, 4:2}[width])
            self.assertEqual(base.engine.batch_prefill.call_count, 14 if width == 1 else 2)

    def test_nearest_rank(self):
        from load_check import summarize
        rows = [dict(first_text_s=i, elapsed_s=i+1) for i in range(1,129)]
        self.assertEqual(summarize(rows[::-1],128)["p99_first_text_s"],127)

    def test_sampler_reference_boundaries(self):
        from check_sampler import reference
        row = np.array([0., 2., 1.], dtype=np.float32)
        options = SimpleNamespace(top_k=0, min_p=0., top_p=1., temperature=1.)
        self.assertEqual(reference(row, options, .99), 0)
        options.top_k = 2
        self.assertEqual(reference(row, options, .99), 2)
        options.top_p = .1
        self.assertEqual(reference(row, options, .99), 1)

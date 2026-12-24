"""Check native call boundaries, slot routing and prompt-tail outputs."""
import io
import json
import runpy
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import call, patch
from bench import pair_equal
import unittest
from unittest.mock import Mock

from bench.pair_equal import decode, prefill


class GridTest(unittest.TestCase):
    def test_one_call_per_position(self):
        for n in (8, 32, 64, 128):
            with self.subTest(users=n):
                engine = Mock()
                calls = []

                def step(tokens, slots, positions):
                    self.assertEqual(slots, list(range(n))[::(-1 if len(calls) % 2 else 1)])
                    self.assertEqual(tokens, [i + len(calls) for i in slots])
                    self.assertEqual(positions, [1024 + len(calls)] * n)
                    calls.append(len(tokens))
                    return [t + 1 for t in tokens]

                engine.batch_step.side_effect = step
                actual = decode(engine, list(range(n)))
                self.assertEqual(calls, [n] * 255)
                self.assertEqual(actual, [list(range(i, i+256)) for i in range(n)])

    def test_long_odd_batch(self):
        for length in (8192, 32768):
            with self.subTest(length=length):
                engine = Mock()
                prompts = [[i] * length for i in range(9)]

                def pair(chunks, slots, pos, emit):
                    self.assertEqual(chunks, [[i] * 128 for i in slots])
                    self.assertEqual(emit, pos == length-128)
                    return slots if emit else None

                engine.batch_prefill_pair.side_effect = pair
                engine.batch_prefill.return_value = 8
                ids, times = prefill(engine, prompts, True)
                self.assertEqual(ids, list(range(9)))
                self.assertEqual(len(times), 9)
                self.assertEqual(times, sorted(times))
                self.assertEqual(times[:8:2], times[1:8:2])
                self.assertEqual(engine.batch_prefill_pair.call_count, length // 128 * 4)
                self.assertEqual(engine.batch_prefill.call_count, length // 128)
                engine.batch_prefill.assert_called_with([8] * 128, 8, length-128)
                engine.batch_step.return_value = ids
                decode(engine, ids, steps=1, prompt_len=length)
                engine.batch_step.assert_called_once_with(ids, list(range(9)), [length] * 9)

    def test_missing_token(self):
        engine = Mock()
        engine.batch_step.return_value = [0] * 7
        with self.assertRaises(RuntimeError):
            decode(engine, list(range(8)))

    def test_pair_boundaries(self):
        engine = Mock()
        prompts = [[i * 1024 + j for j in range(1024)] for i in range(8)]
        calls = []

        def pair(chunks, slots, pos, emit):
            i = 2 * (len(calls) // 8)
            self.assertEqual(slots, [i+1, i])
            self.assertEqual(pos, (len(calls) % 8) * 128)
            self.assertEqual(chunks, [prompts[s][pos:pos+128] for s in slots])
            self.assertEqual(emit, pos == 896)
            calls.append(pos)
            return slots if emit else None

        engine.batch_prefill_pair.side_effect = pair
        ids, _ = prefill(engine, prompts, True)
        self.assertEqual(ids, list(range(8)))
        self.assertEqual(len(calls), 32)


class ReportTest(unittest.TestCase):
    def test_serial_and_paired_clock(self):
        engine = Mock()
        engine.batch_prefill.side_effect = lambda chunk, slot, pos: chunk[-1]
        engine.batch_prefill_pair.return_value = [8, 7]
        prompts = [[i]*128 + [i+7]*128 for i in range(2)]
        for paired, times in [(True, [3, 3]), (False, [3, 6])]:
            with patch.object(pair_equal, "perf_counter", side_effect=[2, 5, 8]):
                self.assertEqual(prefill(engine, prompts, paired), ([7, 8], times))
        self.assertEqual(engine.batch_prefill.call_args_list,
                         [call([i]*128, i, 0) if pos == 0 else call([i+7]*128, i, 128)
                          for i in range(2) for pos in (0, 128)])
        self.assertEqual(prefill(engine, prompts[:1], True)[0], [7])
        with self.assertRaises(ValueError):
            prefill(engine, [prompts[0], prompts[1][:128]], True)
        self.assertEqual(prefill(engine, prompts + prompts[:1], False)[0], [7, 8, 7])
        engine.batch_step.return_value = [0, 1]
        with self.assertRaises(RuntimeError):
            decode(engine, [1])

    def test_report(self):
        engine = Mock()
        class Tokens(list):
            def __mul__(self, count):
                if count > 2:
                    raise AssertionError("excess prompt allocation")
                return super().__mul__(count)

        engine.tok.encode.side_effect = [Tokens([0, 2, 3]), Tokens([1, 3, 4])] * 2
        prompts = [[0, 2, 3, 0], [1, 3, 4, 1]]
        refs = [[2]*256, [3]*256]
        cache = {tuple(prompts[0]): refs[0]}
        engine.generate.return_value = (refs[1], 0.125)
        out = io.StringIO()
        out.flush = Mock()
        with patch.object(pair_equal, "perf_counter", side_effect=[7, 12]*8), \
                patch.object(pair_equal, "prefill", return_value=([2, 3], [1, 3])) as pre, \
                patch.object(pair_equal, "decode", return_value=refs) as dec, redirect_stdout(out):
            for _ in range(2):
                pair_equal.check(engine, 2, 4, cache)
        self.assertEqual(out.flush.call_count, 8)
        engine.generate.assert_called_once_with(prompts[1], 256, 0, [-1])
        self.assertEqual(cache, dict(zip(map(tuple, prompts), refs)))
        order = [False, True, True, False] * 2
        self.assertEqual(pre.call_args_list, [call(engine, prompts, x) for x in order])
        self.assertEqual(dec.call_args_list, [call(engine, [2, 3], prompt_len=4)] * 8)
        self.assertEqual([json.loads(x) for x in out.getvalue().splitlines()],
                         [dict(users=2, pair=x, prefill_s=3, decode_s=5, prompt_len=4, ttft_s=[1, 3],
                               total_tok_s=64, equal=True, actual=refs, reference=refs) for x in order])

    def test_invalid_report(self):
        engine = Mock()
        engine.tok.encode.return_value = [7]
        with self.assertRaises(ValueError):
            pair_equal.check(engine, 2, 128, {})
        engine.tok.encode.side_effect = [[1], [2]]
        engine.generate.side_effect = [([7]*256,), ([7]*255,)]
        with self.assertRaisesRegex(RuntimeError, "isolated"):
            pair_equal.check(engine, 2, 128, {})
        engine.tok.encode.side_effect = engine.generate.side_effect = None
        for length in (255, 257):
            engine.generate.return_value = ([7]*length,)
            with self.assertRaisesRegex(RuntimeError, "isolated"):
                pair_equal.check(engine, 1, 128, {})
        engine.generate.return_value = ([7]*256,)
        for ids in ([], [0, 1]):
            with patch.object(pair_equal, "prefill", return_value=(ids, [1])), self.assertRaisesRegex(RuntimeError, "prompt"):
                pair_equal.check(engine, 1, 128, {})
        for token in (0, 8):
            with patch.object(pair_equal, "prefill", return_value=([0], [1])), \
                    patch.object(pair_equal, "decode", return_value=[[token]*256]), redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(SystemExit, "greedy mismatch"):
                pair_equal.check(engine, 1, 128, {})

    def test_cli(self):
        for length in (None, 1024, 8192, 32768):
            counts = [8, 32, 64, 128] if length is None else [128, 8, 31]
            args = [] if length is None else [*map(str, counts), "--prompt-len", str(length)]
            with patch("sys.argv", ["pair_equal", "m", *args]), patch.object(pair_equal, "Engine") as load, \
                    patch.object(pair_equal, "prefill") as warm, patch.object(pair_equal, "check") as run:
                pair_equal.main()
                load.assert_called_once_with("m", ctx=(length or 1024)+256, mtp=False)
                engine = load.return_value
                engine.batch_init.assert_called_once_with(128)
                warm.assert_called_once_with(engine, [[0]*1024, [1]*1024], True)
                self.assertEqual(run.call_args_list, [call(engine, n, length or 1024, {}) for n in counts])
                self.assertIs(run.call_args_list[0].args[3], run.call_args_list[-1].args[3])
        for args in (["7", "8"], ["8", "129"], ["--prompt-len", "42"], []):
            with patch("sys.argv", ["pair_equal", "m", *args] if args else ["pair_equal"]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                runpy.run_path("bench/pair_equal.py", run_name="__main__")
            self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

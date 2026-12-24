import ctypes
import io
import os
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from bench.paired_grid import check, main


class Fixture:
    def __init__(self, fault, width=128):
        self.width = width
        self.calls = []
        self.buffer = np.empty((128, 4), dtype=np.float32)
        self.fault = fault
        self.h = object()
        self.count = (1 << 32) - 128
        self.packed = self.count
        self.lib = Mock()
        self.lib.tr_packed_launches.side_effect = lambda h: self.packed
        self.lib.tr_paired_launches.side_effect = lambda h: self.count

    def batch_step_with_logits(self, tokens, slots, positions):
        n = len(tokens)
        paired = n % 16 == 0 or ("TR_MMA_TILES" not in os.environ and (n in range(9, 16) or n in range(25, 128)))
        delta = 256 if paired else 0
        if n == self.width:
            delta = {'fallback': 0, 'partial': 255, 'extra': 257, 'tail': 1}.get(self.fault, delta)
        self.count = (self.count + delta) % (1 << 32)
        packed = "TR_MMA_TILES" not in os.environ and (8 <= n <= 16 or 25 <= n <= 128)
        if self.fault == "packed" and n == self.width:
            packed = not packed
        self.packed = (self.packed + 256 * packed) % (1 << 32)
        self.calls.append((list(tokens), list(slots), list(positions)))
        result = np.array([[t, s, p, 0] for t, s, p in zip(tokens, slots, positions)], dtype=np.float32)
        ids = [t % 4 for t in tokens]
        if self.fault == "invalid_id":
            ids[-1] = 4
        if self.fault == 'negative':
            ids[0] = -1
        if self.fault == 'half':
            return ids, result.astype(np.float16)
        if self.fault == 'scalar':
            return ids, result[0, 0]
        if self.fault == 'flat':
            return ids, result.ravel()
        if self.fault == 'double':
            return ids, result.astype(np.float64)
        if len(tokens) == 1:
            if self.fault == 'surplus_ref':
                return ids, np.vstack((result, result))
            if self.fault == 'nan':
                result[0, 0] = np.nan
            if self.fault == 'empty':
                return ids, result[:, :0]
            if self.fault == 'rank':
                return ids, result[:, None, :]
        if len(tokens) == self.width and positions[0] == 2:
            if self.fault == 'surplus':
                return ids, np.vstack((result, result[-1]))
            if self.fault == 'bad_last':
                ids[-1] = -1
            if self.fault == 'lower_id':
                ids[0] -= 1
            if self.fault == 'long_ids':
                return ids + [0], result
            if self.fault == 'batch_half':
                return ids, result.astype(np.float16)
            if self.fault == 'batch_double':
                return ids, result.astype(np.float64)
            if self.fault == 'batch_narrow':
                return ids, result[:, :-1]
            if self.fault == 'batch_wide':
                return ids, np.column_stack((result, ids)).astype(np.float32)
            if self.fault == 'integer':
                return ids, result.view(np.uint32)
            if self.fault == 'alias':
                result[-1] = result[0]
            if self.fault == 'sign':
                result[-1, -1] = -0.0
            if self.fault == 'truncated':
                return ids, result[:-1]
            if self.fault == "wrong_id":
                ids[-1] ^= 1
            if self.fault == "swapped_ids":
                ids[0], ids[1] = ids[1], ids[0]
            if self.fault == "short_ids":
                ids.pop()
        self.buffer[:len(tokens)] = result
        return ids, self.buffer[:len(tokens)]


class GridTest(unittest.TestCase):
    def test_native_greedy_ids(self):
        # A consistent bad ID can match its own isolated reference. Even
        # batch-only corruption can compare equal to a native integer.
        for target in (1, 8):
            for bad in (False, True, 0.0, 0.5, 5e-324, float("nan"), "0", None, np.int32(0)):
                with self.subTest(width=target, bad=bad):
                    engine = Fixture(None)
                    step = engine.batch_step_with_logits

                    def corrupt(tokens, slots, positions):
                        ids, scores = step(tokens, slots, positions)
                        if len(ids) == target:
                            ids[-1] = bad
                        return ids, scores

                    engine.batch_step_with_logits = corrupt
                    with self.assertRaisesRegex(AssertionError, "invalid greedy IDs"):
                        check(engine, 16)

        for container in (bytes, tuple, np.array, np.float32):
            with self.subTest(container=container):
                engine = Fixture(None)
                step = engine.batch_step_with_logits

                def convert(tokens, slots, positions):
                    ids, scores = step(tokens, slots, positions)
                    return container(ids), scores

                engine.batch_step_with_logits = convert
                with self.assertRaisesRegex(AssertionError, "invalid greedy IDs"):
                    check(engine, 16)

    def test_native_logits(self):
        for target in (1, 8):
            for convert in (list, np.ma.array):
                with self.subTest(width=target, convert=convert):
                    engine = Fixture(None)
                    step = engine.batch_step_with_logits

                    def corrupt(tokens, slots, positions):
                        ids, scores = step(tokens, slots, positions)
                        return ids, convert(scores) if len(ids) == target else scores

                    engine.batch_step_with_logits = corrupt
                    with self.assertRaisesRegex(AssertionError, "invalid reference" if target == 1 else "incomplete logits"):
                        check(engine, 16)

    def test_capacity_and_counter_types(self):
        for capacity in (15, 129):
            with self.assertRaisesRegex(ValueError, "16..128"):
                check(Fixture(None), capacity)
        engine = Fixture(None)
        check(engine, 16)
        for counter in (engine.lib.tr_paired_launches, engine.lib.tr_packed_launches):
            self.assertEqual(counter.call_count, 2 * len(engine.calls))
            for args, kwargs in counter.call_args_list:
                self.assertEqual(args, (engine.h,))
                self.assertEqual(kwargs, {})
            self.assertEqual(counter.argtypes, [ctypes.c_void_p])
            self.assertIs(counter.restype, ctypes.c_uint)

    def test_cli_entry(self):
        with patch("sys.argv", ["paired_grid.py", "--help"]), redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as exit_status:
                runpy.run_path("bench/paired_grid.py", run_name="__main__")
        self.assertEqual(exit_status.exception.code, 0)
        self.assertIn("--slots", out.getvalue())
        self.assertIn("--ctx", out.getvalue())

    def test_low_vram_bounds(self):
        with patch.dict(os.environ, {"TR_BATCH_EXACT": "1"}, clear=True), patch("bench.paired_grid.Engine") as load:
            for raw in ("", "12x", "17a", ":17", "00000000017", "-2147483649", "2147483648",
                        "17\u00a0", "١٧", "+", "--17", "++17", "1_7", "²"):
                os.environ["TR_LOWVRAM"] = raw
                with self.subTest(raw=raw), redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    main(["model", "--slots", "16"])
                self.assertIn("signed 32-bit", err.getvalue())
            load.assert_not_called()
            for raw, width in (("-2147483648", 32), ("2147483647", 128), (" +48 ", 48),
                               ("0", 32), ("1", 32), ("2", 16), ("17", 17)):
                os.environ["TR_LOWVRAM"] = raw
                with self.subTest(raw=raw), redirect_stdout(io.StringIO()), patch("bench.paired_grid.check") as run:
                    main(["model", "--slots", str(width)])
                    run.assert_called_once_with(load.return_value, width)
                if width < 128:
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main(["model", "--slots", str(width + 1)])

    def test_first_tile_errors(self):
        for fault, message in (("packed", "packed launches"), ("fallback", "paired launches"),
                               ("extra", "paired launches"), ("sign", "logit mismatch"),
                               ("batch_half", "incomplete logits"), ("batch_double", "incomplete logits"),
                               ("batch_wide", "incomplete logits"), ("batch_narrow", "incomplete logits")):
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, message):
                check(Fixture(fault, 16), 16)
        with self.assertRaisesRegex(AssertionError, "packed launches"):
            check(Fixture("packed", 17), 17)

    def test_smaller_id(self):
        # At position two, slot one comes first with ID one.
        with self.assertRaisesRegex(AssertionError, "ID mismatch"):
            check(Fixture("lower_id", 16), 16)

    def test_complete(self):
        engine = Fixture(None)
        check(engine)
        calls = iter(engine.calls)
        for slot in range(128):
            for pos in range(3):
                self.assertEqual(next(calls, None), ([3000 + 3 * slot + pos], [slot], [pos]))
        for width in range(8, 129):
            order = list(range(width - 1, -1, -1))
            for pos in range(3):
                tokens = [3000 + 3 * slot + pos for slot in order]
                self.assertEqual(next(calls, None), (tokens, order, [pos] * width))
                order = order[-1:] + order[:-1]
        self.assertIsNone(next(calls, None))

    def test_partial_pairs(self):
        for settings in ({}, {"TR_MMA_TILES": "2"}):
            with patch.dict(os.environ, settings, clear=True):
                check(Fixture(None))
                for width in (9, 15, 25, 31, 33, 40, 47, 49, 56, 63, 65, 72, 73, 79,
                              81, 88, 89, 95, 97, 104, 105, 111, 113, 120, 121, 127):
                    with self.assertRaisesRegex(AssertionError, "paired launches"):
                        check(Fixture("extra" if settings else "fallback", width))

    def test_packed(self):
        for settings in ({}, {"TR_MMA_TILES": "2"}):
            with patch.dict(os.environ, settings, clear=True):
                for width in (8, 9, 10, 15, 16, 17, 24, 25, 31, 32, 33, 37, 48, 64, 65, 74, 95, 96, 97, 111, 127, 128):
                    with self.assertRaisesRegex(AssertionError, "packed launches"):
                        check(Fixture("packed", width))

    def test_dispatch(self):
        for fault, width in [('fallback', 16), ('partial', 32), ('extra', 128), ('tail', 127)]:
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, "paired launches"):
                check(Fixture(fault, width), max(16, width))

    def test_bad_references(self):
        for fault in ('nan', 'empty', 'rank', 'surplus_ref', 'double', 'half', 'flat', 'scalar'):
            engine = Fixture(fault)
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, "invalid reference"):
                check(engine)
            self.assertEqual(len(engine.calls), 1)

    def test_environment(self):
        valid = dict(TR_BATCH_EXACT="1", TR_MMA_TILES="2")
        with patch("bench.paired_grid.Engine") as engine, patch("bench.paired_grid.check") as run:
            for name, value in (("TR_BATCH_EXACT", "0"), ("TR_BATCH_WIDE", "1"),
                                ("TR_BATCH_WIDE", "01"), ("TR_MMA_TILES", "1"),
                                ("TR_MMA_RT", "2"), ("TR_MMA", "0")):
                with self.subTest(name=name, value=value), patch.dict(os.environ, {**valid, name: value}, clear=True):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                        main(["model"])
                    self.assertEqual(err.exception.code, 2)
                    engine.assert_not_called()
            with patch.dict(os.environ, valid, clear=True), redirect_stdout(io.StringIO()) as output:
                main(["model"])
            self.assertIn("full paired grid passed for widths 8..128", output.getvalue())
            engine.assert_called_once_with("model", ctx=1536, mtp=False)
            engine.return_value.batch_init.assert_called_once_with(128)
            run.assert_called_once_with(engine.return_value, 128)
            run.reset_mock()
            with patch.dict(os.environ, {"TR_BATCH_EXACT": "1"}, clear=True), redirect_stdout(io.StringIO()):
                main(["model"])
            run.assert_called_once_with(engine.return_value, 128)

    def test_native_ids(self):
        for fault, error in (("wrong_id", "ID mismatch"), ("swapped_ids", "ID mismatch"),
                             ("short_ids", "invalid greedy IDs"), ("long_ids", "invalid greedy IDs"),
                             ("negative", "invalid greedy IDs"), ("bad_last", "invalid greedy IDs"),
                             ("invalid_id", "invalid greedy IDs")):
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, error):
                check(Fixture(fault, 16), 16)

    def test_partial_capacity(self):
        env = dict(TR_BATCH_EXACT="1", TR_MMA_TILES="2")
        with patch.dict(os.environ, env, clear=True), patch("bench.paired_grid.Engine") as load:
            for n in (15, 129):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["model", "--slots", str(n)])
            load.assert_not_called()
            for n in (16, 33):
                engine = Fixture(None)
                engine.batch_init = Mock()
                load.return_value = engine
                with redirect_stdout(io.StringIO()) as output:
                    main(["model", "--slots", str(n)])
                engine.batch_init.assert_called_once_with(n)
                self.assertEqual([len(c[0]) for c in engine.calls],
                                 [1] * (3 * n) + [w for w in range(8, n + 1) for _ in range(3)])
                self.assertIn(f"partial paired grid passed for widths 8..{n}", output.getvalue())

    def test_compact_packed(self):
        env = dict(TR_BATCH_EXACT="1", TR_LOWVRAM="1")
        with patch.dict(os.environ, env, clear=True), patch("bench.paired_grid.Engine") as load:
            for args in (["--ctx", "15", "--slots", "32"], ["--slots", "33"]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["model"] + args)
            load.assert_not_called()
            engine = Fixture(None)
            engine.batch_init = Mock()
            load.return_value = engine
            with redirect_stdout(io.StringIO()) as output:
                main(["model", "--ctx", "128", "--slots", "32"])
            self.assertIn("partial paired grid passed for widths 8..32 at positions 0..2, ctx=128", output.getvalue())
            load.assert_called_once_with("model", ctx=128, mtp=False)
            engine.batch_init.assert_called_once_with(32)
            for width in (8, 16, 32):
                with self.assertRaisesRegex(AssertionError, "packed launches"):
                    check(Fixture("packed", width), 32)

    def test_native_width_limit(self):
        with patch.dict(os.environ, {"TR_BATCH_EXACT": "1"}, clear=True), patch("bench.paired_grid.Engine") as load:
            for raw in ("16", "bad", "1_6", "2147483648"):
                os.environ["TR_LOWVRAM"] = raw
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["model", "--slots", "17"])
            load.assert_not_called()
            os.environ["TR_LOWVRAM"] = "16"
            with redirect_stdout(io.StringIO()), patch("bench.paired_grid.check") as run:
                main(["model", "--slots", "16", "--ctx", "16"])
            load.assert_called_once_with("model", ctx=16, mtp=False)
            run.assert_called_once_with(load.return_value, 16)

    def test_invalid_batch_layout(self):
        for fault in ('surplus', 'integer', 'batch_half', 'batch_double', 'batch_wide', 'batch_narrow', 'truncated'):
            for width in (8, 15, 16, 128):
                with self.subTest(fault=fault, width=width), self.assertRaisesRegex(AssertionError, "incomplete logits"):
                    check(Fixture(fault, width), max(16, width))

    def test_corrupt_last_tile(self):
        for fault in ('alias', 'sign', 'truncated'):
            for width in (8, 15, 17, 31, 48, 80, 96, 112, 127, 128):
                with self.subTest(fault=fault, width=width), self.assertRaises(AssertionError):
                    check(Fixture(fault, width), max(16, width))

import io
import os
import unittest
from contextlib import redirect_stderr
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

    def batch_step_logits(self, tokens, slots, positions):
        n = len(tokens)
        paired = n % 16 == 0 or ("TR_MMA_TILES" not in os.environ and (n in range(9, 16) or n in range(25, 64)))
        delta = 256 if paired else 0
        if n == self.width:
            delta = {'fallback': 0, 'partial': 255, 'extra': 257, 'tail': 1}.get(self.fault, delta)
        self.count = (self.count + delta) % (1 << 32)
        packed = "TR_MMA_TILES" not in os.environ and n in (8, 16, 32, 64, 128)
        if self.fault == "packed" and n == self.width:
            packed = not packed
        self.packed = (self.packed + 256 * packed) % (1 << 32)
        self.calls.append((list(tokens), list(slots), list(positions)))
        result = np.array([[t, s, p, 0] for t, s, p in zip(tokens, slots, positions)], dtype=np.float32)
        if self.fault == 'double':
            return result.astype(np.float64)
        if len(tokens) == 1:
            if self.fault == 'surplus_ref':
                return np.vstack((result, result))
            if self.fault == 'nan':
                result[0, 0] = np.nan
            if self.fault == 'empty':
                return result[:, :0]
            if self.fault == 'rank':
                return result[:, None, :]
        if len(tokens) == self.width and positions[0] == 2:
            if self.fault == 'surplus':
                return np.vstack((result, result[-1]))
            if self.fault == 'integer':
                return result.view(np.uint32)
            if self.fault == 'alias':
                result[-1] = result[0]
            if self.fault == 'sign':
                result[-1, -1] = -0.0
            if self.fault == 'truncated':
                return result[:-1]
        self.buffer[:len(tokens)] = result
        return self.buffer[:len(tokens)]


class GridTest(unittest.TestCase):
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
                for width in (9, 15, 25, 31, 33, 40, 47, 49, 56, 63):
                    with self.assertRaisesRegex(AssertionError, "paired launches"):
                        check(Fixture("extra" if settings else "fallback", width))

    def test_packed(self):
        for settings in ({}, {"TR_MMA_TILES": "2"}):
            with patch.dict(os.environ, settings, clear=True):
                for width in (8, 16, 24, 32, 48, 64, 80, 128):
                    with self.assertRaisesRegex(AssertionError, "packed launches"):
                        check(Fixture("packed", width))

    def test_dispatch(self):
        for fault, width in [('fallback', 16), ('partial', 32), ('extra', 128), ('tail', 127)]:
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, "paired launches"):
                check(Fixture(fault, width))

    def test_bad_references(self):
        for fault in ('nan', 'empty', 'rank', 'surplus_ref', 'double'):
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
            with patch.dict(os.environ, valid, clear=True):
                main(["model"])
            engine.assert_called_once_with("model", ctx=1536, mtp=False)
            engine.return_value.batch_init.assert_called_once_with(128)
            run.assert_called_once_with(engine.return_value)
            run.reset_mock()
            with patch.dict(os.environ, {"TR_BATCH_EXACT": "1"}, clear=True):
                main(["model"])
            run.assert_called_once_with(engine.return_value)

    def test_invalid_batch_layout(self):
        for fault in ('surplus', 'integer'):
            for width in (8, 15, 16, 128):
                with self.subTest(fault=fault, width=width), self.assertRaisesRegex(AssertionError, "incomplete logits"):
                    check(Fixture(fault, width))

    def test_corrupt_last_tile(self):
        for fault in ('alias', 'sign', 'truncated'):
            for width in (8, 15, 17, 31, 48, 80, 96, 112, 127, 128):
                with self.subTest(fault=fault, width=width), self.assertRaises(AssertionError):
                    check(Fixture(fault, width))

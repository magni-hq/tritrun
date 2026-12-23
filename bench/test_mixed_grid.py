import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np

from bench.mixed_grid import check, main


class Fixture:
    def __init__(self, fault=None):
        self.buffer = np.empty((128, 8), dtype=np.float32)
        self.fault = fault
        self.calls = []
        self.positions = [0] * 128

    def batch_step_with_logits(self, tokens, slots, positions):
        self.calls.append((tokens.copy(), slots.copy(), positions.copy()))
        n = len(slots)
        ids = []
        scores = self.buffer[:n]
        for i, (token, slot, pos) in enumerate(zip(tokens, slots, positions)):
            if pos and self.positions[slot] != pos:
                raise ValueError("invalid position")
            self.positions[slot] = pos + 1
            ids.append((slot + pos + 1) % 8)
            scores[i] = [token, slot, pos, 0, 0, 0, 0, 0]
        if self.fault == "rank":
            return ids, scores[0]
        if self.fault == "negative":
            ids[:] = [-1] * n
        if self.fault == "boundary":
            ids[:] = [scores.shape[1]] * n
        if self.fault == "double":
            return ids, scores.astype(np.float64)
        if self.fault == "extra_id":
            ids.append(0)
        if self.fault == "extra_row":
            return ids, np.vstack((scores, scores[-1]))
        if self.fault in ("nan", "inf", "-inf"):
            scores[:, -1] = float(self.fault)
        if self.fault == "empty":
            return ids, scores[:, :0]
        if n == 128 and positions[-1] == 2:
            if self.fault == "id":
                ids[-1] ^= 1
            if self.fault == "short":
                ids.pop()
            if self.fault == "bits":
                scores[-1, -1] = -0.0
            if self.fault == "truncated":
                return ids, scores[:-1]
            if self.fault == "dtype":
                return ids, scores.astype(np.float64)
        return ids, scores


class MixedGridTest(unittest.TestCase):
    def test_schedule(self):
        engine = Fixture()
        check(engine)
        calls = iter(engine.calls)

        def expect(slots, positions):
            tokens = [3000 + s if p == 0 else (s + p) % 8 for s, p in zip(slots, positions)]
            self.assertEqual(next(calls), (tokens, slots, positions))

        for slot in range(128):
            for pos in range(4 if slot % 2 else 3):
                expect([slot], [pos])
        for width in range(8, 129):
            expect(list(range(width))[1::2], [0] * (width // 2))
            order = list(reversed(range(width)))
            for pos in range(3):
                expect(order, [pos + (s & 1) for s in order])
                order = order[-1:] + order[:-1]
        self.assertIsNone(next(calls, None))

    def test_consistently_invalid_outputs(self):
        # The reference and every batch agree. Reject on the first call.
        reasons = {
            "invalid greedy IDs": ("negative", "boundary", "extra_id"),
            "invalid logits": ("double", "extra_row"),
            "invalid reference shape": ("rank", "empty"),
            "nonfinite reference": ("nan", "inf", "-inf"),
        }
        for reason, faults in reasons.items():
            for fault in faults:
                engine = Fixture(fault)
                with self.subTest(fault=fault):
                    with self.assertRaisesRegex(AssertionError, reason):
                        check(engine)
                    self.assertEqual(len(engine.calls), 1)

    def test_faults(self):
        for fault in ("id", "short", "bits", "truncated", "dtype"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                check(Fixture(fault))

    def test_cli(self):
        with patch("bench.mixed_grid.Engine") as factory, patch("bench.mixed_grid.check") as run:
            for env in ({}, {"TR_BATCH_EXACT": "0"}, {"TR_BATCH_EXACT": "1", "TR_BATCH_WIDE": "1"}):
                with patch.dict(os.environ, env, clear=True), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        main(["model"])
                    self.assertEqual(err.exception.code, 2)
                    factory.assert_not_called()
            with patch.dict(os.environ, {"TR_BATCH_EXACT": "1"}, clear=True), redirect_stdout(io.StringIO()):
                main(["model"])
            factory.assert_called_once_with("model", ctx=1536, mtp=False)
            factory.return_value.batch_init.assert_called_once_with(128)
            run.assert_called_once_with(factory.return_value)

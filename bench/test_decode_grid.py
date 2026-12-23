"""CPU checks for decode grid coverage and comparison failures."""
import io
import os
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from bench.decode_grid import check, main


class Recorder:
    def __init__(self, capacity, fault=None):
        self.capacity = capacity
        self.fault = fault
        self.calls = []

    def batch_step_logits(self, tokens, slots, positions):
        width = len(tokens)
        self.calls.append((tokens, slots, positions))
        scores = np.tile([tokens[0], positions[0]], (width, 1)).astype(np.float32)
        if width == self.capacity:
            if self.fault == "missing":
                return scores[:-1]
            if self.fault == "changed":
                scores[-1, 1] += 1
        return scores


class DecodeGridTest(unittest.TestCase):
    @patch.dict(os.environ, TR_BATCH_EXACT="1", TR_BATCH_WIDE="0", TR_MMA="5")
    @patch("bench.decode_grid.check")
    @patch("bench.decode_grid.Engine")
    def test_requested_allocation(self, engine, verify):
        for args, expected in [([], 128), (["--capacity", "32"], 32)]:
            engine.reset_mock()
            verify.reset_mock()
            main(["model"] + args)
            engine.return_value.batch_init.assert_called_once_with(expected)
            verify.assert_called_once_with(engine.return_value)

    @patch.dict(os.environ, TR_BATCH_EXACT="1", TR_BATCH_WIDE="0", TR_MMA="5")
    @patch("bench.decode_grid.Engine")
    def test_disabled_mma(self, engine):
        for threshold in ("0", "9", ""):
            with patch.dict(os.environ, TR_MMA=threshold), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(["model"])
        engine.assert_not_called()

    def test_coverage(self):
        for capacity, widths in (
            (8, [1, 7, 8]),
            (32, [1, 8, 9, 16, 31, 32]),
            (47, [1, 8, 9, 16, 31, 32, 46, 47]),
            (64, [1, 8, 9, 16, 31, 32, 63, 64]),
            (128, [1, 8, 9, 16, 31, 32, 64, 127, 128]),
        ):
            engine = Recorder(capacity)
            with self.subTest(capacity=capacity), redirect_stdout(io.StringIO()):
                check(engine)
                self.assertEqual(engine.calls, [
                    ([token] * n, list(reversed(range(n))), [pos] * n)
                    for n in widths for pos, token in enumerate((101, 239, 972))
                ])

    def test_last_row(self):
        for fault in ("missing", "changed"):
            with self.subTest(fault=fault), redirect_stdout(io.StringIO()):
                with self.assertRaises(AssertionError):
                    check(Recorder(32, fault))


if __name__ == "__main__":
    unittest.main()

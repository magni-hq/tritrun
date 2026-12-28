"""CPU regression for the mixed prefill and decode parity check."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from bench.batch_equal import check_mixed
from bench.test_ragged_equal import Recorder


class MixedRecorder(Recorder):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault

    def batch_prefill(self, tokens, slot, position=0):
        return super().batch_prefill(tokens, slot, position)

    def batch_step_with_logits(self, tokens, slots, positions):
        ids = self.batch_step(tokens, slots, positions)
        scores = np.zeros((len(ids), 65521), dtype=np.float32)
        scores[np.arange(len(ids)), ids] = 1
        if self.fault == "prefix":
            ids[2] = (ids[2] + 1) % scores.shape[1]
            scores[2, ids[2]] = 2
        if self.fault == "nonfinite":
            scores[2, 0] = -np.inf
        if self.fault == "id":
            ids[2] += 1
        return ids, scores

    def batch_step_logits(self, *args):
        return self.batch_step_with_logits(*args)[1]


class MixedParity(unittest.TestCase):
    def test_mixed(self):
        with redirect_stdout(io.StringIO()):
            check_mixed(MixedRecorder())

    def test_interior_faults(self):
        for fault in ("prefix", "nonfinite", "id"):
            with self.subTest(fault=fault), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(AssertionError, "mixed"):
                    check_mixed(MixedRecorder(fault))

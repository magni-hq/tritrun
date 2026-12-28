"""CPU checks for the uneven final tile in the greedy parity sweep."""
import io
import json
import unittest
from contextlib import redirect_stdout

import numpy as np

from bench.batch_equal import check_tiles
from bench.test_ragged_equal import Recorder


class TileRecorder(Recorder):
    @staticmethod
    def predict(history):
        return Recorder.predict(history) % 257

    def batch_prefill(self, tokens, slot, position=0):
        return super().batch_prefill(tokens, slot, position)

    def batch_step(self, tokens, slots, positions):
        if any(len(self.history[s]) != p for s, p in zip(slots, positions)):
            raise ValueError("position gap")
        return super().batch_step(tokens, slots, positions)

    def batch_step_logits(self, tokens, slots, positions):
        ids = self.batch_step(tokens, slots, positions)
        scores = np.zeros((len(ids), 257), dtype=np.float32)
        scores[np.arange(len(ids)), ids] = 1
        return self.transform(scores)


def run_tile(count, transform, output):
    engine = TileRecorder()
    engine.transform = transform
    with redirect_stdout(output):
        check_tiles(engine, count)


class TileLogits(unittest.TestCase):
    def test_uneven_tiles(self):
        for count in (31, 63, 127):
            with self.subTest(count=count):
                output = io.StringIO()
                run_tile(count, lambda x: x, output)
                report = json.loads(output.getvalue())
                self.assertEqual(report["tile_rows"], count)
                self.assertEqual(len(report["actual"]), count)
                self.assertEqual(report["actual"], report["reference"])

    def test_invalid_logits_fail_before_report(self):
        faults = {
            "extra": lambda x: np.vstack((x, x[-1])),
            "missing": lambda x: x[:-1],
            "vector": lambda x: x[:, 0],
            "tensor": lambda x: x[:, :, None],
            "empty": lambda x: x[:, :0],
            "half": lambda x: x.astype(np.float16),
            "double": lambda x: x.astype(np.float64),
            "infinite": lambda x: np.where(x == 1, np.float32(np.inf), x),
            "nan": lambda x: np.where(x == 1, np.float32(np.nan), x),
        }
        for count in (31, 63, 127):
            for name, transform in faults.items():
                with self.subTest(count=count, fault=name):
                    output = io.StringIO()
                    with self.assertRaisesRegex(AssertionError, "invalid tile logits"):
                        run_tile(count, transform, output)
                    self.assertEqual(output.getvalue(), "")

    def test_wrong_token_in_final_row(self):
        def corrupt(scores):
            scores[-1] = np.roll(scores[-1], 1)
            return scores

        with self.assertRaisesRegex(AssertionError, "incorrect tile offset"):
            run_tile(31, corrupt, io.StringIO())

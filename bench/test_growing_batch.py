"""Host checks for continuous prompt admission and ragged decode."""
import unittest

from bench.growing_batch import check
from bench.test_ragged_equal import Recorder


class Stream(Recorder):
    @staticmethod
    def predict(history):
        return (len(history) + 17 * history[-1] + history[0]) % 65521


class GrowingBatch(unittest.TestCase):
    def test_all_widths(self):
        engine = Recorder()
        row = check(engine, 384)
        self.assertEqual(row["actual"], row["reference"])
        self.assertEqual(row["checked"], 16456)
        self.assertEqual(len(engine.calls), 241)
        for width, (slots, positions) in enumerate(engine.calls[::2], 8):
            self.assertEqual(sorted(slots), list(range(width)))
            self.assertEqual(len(set(positions)), width)
            if width == 8:
                continue
            owners, pos = engine.calls[2 * (width - 8) - 1]
            left = (width - 1) // 2
            tail = 129 - width
            self.assertEqual(len(owners), 128)
            self.assertEqual(owners[left:left+tail], [width-1] * tail)
            self.assertEqual(pos[left:left+tail], list(range(384, 384+tail)))
            self.assertEqual(sorted(owners[:left] + owners[left+tail:]), list(range(width-1)))
            self.assertEqual(len(set(pos)), 128)
            self.assertEqual(dict(zip(slots, positions)),
                             {s: p + 1 for s, p in zip(owners, pos)})

    def test_failures(self):
        class Broken(Stream):
            def batch_step(self, *args):
                ids = super().batch_step(*args)
                if len(self.calls) == target:
                    ids[row] += 1
                return ids

        for target, row, slot, index in [(2, 123, 8, 0), (2, 124, 3, 2),
                                         (3, 3, 8, 1), (241, 62, 127, 1)]:
            with self.assertRaises(AssertionError) as failure:
                check(Broken())
            detail = failure.exception.args[0]
            self.assertEqual((detail["slot"], detail["output_index"]), (slot, index))

    def test_short_outputs(self):
        engine = Stream()
        engine.generate = lambda *args: ([], {})
        with self.assertRaisesRegex(ValueError, "short reference"):
            check(engine)
        engine = Stream()
        engine.batch_step = lambda *args: []
        with self.assertRaisesRegex(ValueError, "prediction count"):
            check(engine)

    def test_prefix(self):
        for prefix in (0, 256, 385):
            with self.assertRaises(ValueError):
                check(Recorder(), prefix)

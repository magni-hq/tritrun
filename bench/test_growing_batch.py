"""Host checks for continuous prompt admission and ragged decode."""
import unittest
import json
from pathlib import Path
import runpy
import sys
from io import StringIO
from unittest.mock import patch

from bench.growing_batch import check
from bench.test_ragged_equal import Recorder


class Stream(Recorder):
    def generate(self, tokens, steps, drafts, eos):
        if drafts != 0 or eos != [-1]:
            raise ValueError("unexpected reference settings")
        return super().generate(tokens, steps, drafts, eos)

    @staticmethod
    def predict(history):
        return (len(history) + 17 * history[-1] + history[0]) % 65521


class GrowingBatch(unittest.TestCase):
    def test_all_widths(self):
        engine = Recorder()
        row = check(engine, 384)
        self.assertEqual(row["actual"], row["reference"])
        self.assertEqual(row["lengths"], [1, 31, 32, 33, 63, 64, 127, 128]
                         + list(range(504, 384, -1)))
        self.assertEqual([len(ids) for ids in row["actual"]],
                         [242]*8 + list(range(240, 0, -2)))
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
                    ids[row] += delta
                return ids

        for target, row, slot, index, pos, delta in [
                (2, 123, 8, 0, 631, 1), (2, 124, 3, 2, 34, -1),
                (3, 3, 8, 1, 632, 1), (241, 62, 127, 1, 513, -1)]:
            # Check the first bad record before any later predictions can diverge.
            with self.assertRaises(AssertionError) as failure:
                check(Broken())
            detail = failure.exception.args[0]
            self.assertEqual((detail["slot"], detail["output_index"], detail["position"]),
                             (slot, index, pos))
            self.assertEqual(detail["actual"] - detail["expected"], delta)

    def test_short_outputs(self):
        engine = Stream()
        engine.generate = lambda *args: ([], {})
        with self.assertRaisesRegex(ValueError, "short reference"):
            check(engine)
        engine = Stream()
        engine.batch_step = lambda *args: []
        with self.assertRaisesRegex(ValueError, "prediction count"):
            check(engine)

    def test_excess_outputs(self):
        engine = Stream()
        engine.generate = lambda ids, n, *args: ([0]*(n+1), {})
        with self.assertRaisesRegex(ValueError, "reference"):
            check(engine)
        engine = Stream()
        engine.batch_step = lambda tokens, *args: [0]*(len(tokens)+1)
        with self.assertRaisesRegex(ValueError, "prediction count"):
            check(engine)

    def test_command(self):
        for argv, prefix, ctx in [([], 512, 1280), (["--prefix", "1024"], 1024, 1536)]:
            engine = Stream()
            engine.batch_init = unittest.mock.Mock()
            with patch("tritrun.engine.Engine", return_value=engine) as create, \
                    patch.object(sys, "argv", ["growing_batch.py", "test.gguf", *argv]), \
                    patch.object(sys, "stdout", new_callable=StringIO) as output:
                runpy.run_path(str(Path(__file__).with_name("growing_batch.py")), run_name="__main__")
            create.assert_called_once_with("test.gguf", ctx=ctx, mtp=False)
            engine.batch_init.assert_called_once_with(128)
            self.assertEqual(json.loads(output.getvalue()), check(Stream(), prefix))

    def test_prefix(self):
        for prefix in (0, 256, 383, 385, 511, 513):
            with self.assertRaises(ValueError):
                check(Recorder(), prefix)

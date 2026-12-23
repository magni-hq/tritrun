import unittest

from bench.rising_equal import check
from bench.test_ragged_equal import Recorder


class Rising(unittest.TestCase):
    def test_all_widths(self):
        engine = Recorder()
        row = check(engine)
        self.assertEqual(row["step_widths"], list(range(8, 129)))
        self.assertEqual(row["actual"], row["reference"])
        self.assertEqual(sum(map(len, row["actual"])), 8356)
        self.assertEqual(len(engine.calls), 121)
        for width, (slots, positions) in enumerate(engine.calls, 8):
            self.assertEqual(set(slots), set(range(128-width, 128)))
            self.assertEqual(len(set(positions)), width)

    def test_bad_tail(self):
        class Broken(Recorder):
            def batch_step(self, *args):
                tokens = super().batch_step(*args)
                if len(tokens) == 65:
                    tokens[-1] += 1
                return tokens

        with self.assertRaisesRegex(AssertionError, "output_index"):
            check(Broken())

    def test_short_and_extra(self):
        for delta in (-1, 1):
            class Broken(Recorder):
                def batch_step(self, *args):
                    tokens = super().batch_step(*args)
                    if len(tokens) == 9:
                        return tokens[:-1] if delta < 0 else tokens + [0]
                    return tokens

            with self.assertRaisesRegex(ValueError, "expected 9"):
                check(Broken())

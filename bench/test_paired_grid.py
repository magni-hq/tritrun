import unittest

import numpy as np

from bench.paired_grid import check


class Fixture:
    def __init__(self, fault, width=128):
        self.width = width
        self.calls = []
        self.fault = fault

    def batch_step_logits(self, tokens, slots, positions):
        self.calls.append((len(tokens), positions[0]))
        result = np.array([[t, s, p, 0] for t, s, p in zip(tokens, slots, positions)], dtype=np.float32)
        if len(tokens) == self.width and positions[0] == 2:
            if self.fault == 'alias':
                result[-1] = result[0]
            if self.fault == 'sign':
                result[-1, -1] = -0.0
            if self.fault == 'truncated':
                return result[:-1]
        return result


class GridTest(unittest.TestCase):
    def test_complete(self):
        engine = Fixture(None)
        check(engine)
        positions = [(1, pos) for pos in range(3)] * 128
        positions.extend((w, pos) for w in range(8, 129) for pos in range(3))
        self.assertEqual(engine.calls, positions)

    def test_corrupt_last_tile(self):
        for fault in ('alias', 'sign', 'truncated'):
            for width in (8, 17, 48, 80, 96, 112, 127, 128):
                with self.subTest(fault=fault, width=width), self.assertRaises(AssertionError):
                    check(Fixture(fault, width))

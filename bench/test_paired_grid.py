import unittest

import numpy as np

from bench.paired_grid import check


class Fixture:
    def __init__(self, fault):
        self.fault = fault

    def batch_step_logits(self, tokens, slots, positions):
        result = np.array([[t, s, p, 0] for t, s, p in zip(tokens, slots, positions)], dtype=np.float32)
        if len(tokens) == 128 and positions[0] == 2:
            if self.fault == 'alias':
                result[-1] = result[-9]
            if self.fault == 'sign':
                result[-1, -1] = -0.0
            if self.fault == 'truncated':
                return result[:-1]
        return result


class GridTest(unittest.TestCase):
    def test_complete(self):
        check(Fixture(None))

    def test_corrupt_last_tile(self):
        for fault in ('alias', 'sign', 'truncated'):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                check(Fixture(fault))

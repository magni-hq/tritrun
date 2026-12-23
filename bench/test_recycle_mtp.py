"""CPU checks of the slot replacement schedule and failure detection."""
import unittest

from bench.recycle_mtp import check
from bench.test_ragged_equal import Recorder


class Draft(Recorder):
    def __init__(self, fault=None):
        super().__init__()
        self.drafted = self.accepted = 0
        self.valid = set()
        self.fault = fault

    def batch_prefill(self, tokens, slot, position):
        self.valid.discard(slot)
        return super().batch_prefill(tokens, slot, position)

    def prefill(self, tokens, slot, position):
        value = super().batch_prefill(tokens, slot, position)
        self.valid.add(slot)
        return value

    def step(self, tokens, slots, positions):
        if not self.valid.issuperset(slots):
            if self.fault == "stale":
                return []
            if self.fault == "early":
                self.history[slots[0]][0] += 1
            if self.fault == "charged":
                self.drafted += len(tokens)
            raise ValueError("stale")
        rows = []
        for t, s, p in zip(tokens, slots, positions):
            row = [self.prefill([t], s, p)]
            self.drafted += 1
            if s % 2:
                row.append(self.prefill(row, s, p+1))
                self.accepted += 1
            rows.append(row)
        return rows


class Replacement(unittest.TestCase):
    def test_sweep(self):
        e = Draft()
        for width in range(8, 129):
            row = check(e, e, width)
            self.assertEqual(row['drafted'], 5*width-2)
            self.assertEqual(row['accepted'], 5*(width//2)-(width-1)%2)

    def test_failures(self):
        for fault in ("early", "stale", "charged"):
            e = Draft(fault)
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                check(e, e, 8)

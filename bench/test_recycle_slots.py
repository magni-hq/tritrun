"""CPU checks for the slot reuse comparator."""
import unittest

from bench.recycle_slots import check


class Fixture:
    def __init__(self, fault=None):
        self.state = {}
        self.positions = {}
        self.fault = fault

    def generate(self, prompt, count, drafts, eos):
        return [sum(prompt) + i for i in range(count)], {}

    def batch_prefill(self, chunk, slot, pos):
        if not pos and slot in self.state and self.fault == "neighbor":
            self.state[64] += 1
        if not pos and (self.fault != "stale" or slot not in self.state):
            self.state[slot] = 0
        if pos and self.positions[slot] != pos:
            raise ValueError("noncontiguous prompt")
        self.positions[slot] = pos + len(chunk)
        self.state[slot] += sum(chunk)
        return self.state[slot]

    def batch_step(self, tokens, slots, positions):
        for token, slot, pos in zip(tokens, slots, positions):
            if self.positions[slot] != pos:
                raise ValueError("noncontiguous decode")
            if token != self.state[slot]:
                raise AssertionError("input differs from previous prediction")
            self.positions[slot] += 1
            self.state[slot] += 1
        return [self.state[s] for s in slots]


class RecycleTest(unittest.TestCase):
    def test_width(self):
        for width in (0, 128):
            with self.assertRaises(ValueError):
                check(Fixture(), width)

    def test_reuse(self):
        for width in (1, 2, 4, 7, 31, 63, 127):
            with self.subTest(width=width):
                self.assertEqual(check(Fixture(), width), 25 + 24 * width)
                for fault in ("stale", "neighbor"):
                    with self.assertRaises(AssertionError):
                        check(Fixture(fault), width)

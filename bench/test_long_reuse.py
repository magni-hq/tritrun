"""Test the scheduling and comparison logic without CUDA."""
import unittest
from bench.long_reuse import check


class Recorder:
    def __init__(self, fault=None):
        self.fault = fault
        self.state = {}
        self.replaced = self.rejected = 0

    def generate(self, p, tokens, drafts, eos):
        start = p[0]*1000
        return list(range(start, start+tokens)), dict(drafted=drafts)

    def batch_init(self, n):
        self.capacity = n

    def batch_prefill(self, p, s, pos):
        if not pos:
            self.replaced += s in self.state
            self.state[s] = (0, p[0]*1000)
        old, token = self.state[s]
        if old != pos or s not in range(self.capacity) or len(p) > 128:
            raise AssertionError("bad chunk")
        self.state[s] = (pos+len(p), token)
        return token

    def batch_step(self, ids, slots, positions):
        if len(set(slots)) != len(ids):
            raise AssertionError("slot collision")
        for s, p, t in zip(slots, positions, ids):
            if self.state[s] != (p, t):
                self.rejected += 1
                if self.fault == 'accept':
                    return ids
                raise ValueError()
        for s, p, t in zip(slots, positions, ids):
            self.state[s] = (p+1, t+1)
        out = [t+1 for t in ids]
        if self.replaced:
            if self.fault == 'drop':
                return out[:-1]
            if self.fault == 'neighbor':
                out[next(i for i, t in enumerate(ids) if t//1000 < self.capacity)] += 1
        return out


class TestReuse(unittest.TestCase):
    def exercise(self, n, tokens, fault=None):
        e = Recorder(fault)
        long = [[i]*257 for i in range(n)]
        short = [[i]*129 for i in range(n, 3*n)]
        row = check(e, long, short, tokens)
        self.assertEqual((e.replaced, e.rejected), (n, 1))
        self.assertEqual(sum(map(len, row['actual'])), 3*n*tokens)

    def test_reuse(self):
        for n, tokens in [(4, 3), (8, 256), (16, 8), (32, 9), (64, 11)]:
            self.exercise(n, tokens)

    def test_faults(self):
        for fault in ('accept', 'drop', 'neighbor'):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                self.exercise(8, 6, fault)


if __name__ == '__main__':
    unittest.main()

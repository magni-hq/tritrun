"""Exercise the binding and accounting without CUDA."""
import ctypes
import unittest
from types import SimpleNamespace
from tritrun.batch_mtp import BatchMTP


def chain(h, n, tokens, slots, pos, depth, rows, counts):
    for i in range(n):
        if pos[i] < 0:
            return -1
        counts[i] = 1 + slots[i] % (depth+1)
        for j in range(counts[i]):
            rows[i*(depth+1)+j] = tokens[i] + j
    return 0


class TestChain(unittest.TestCase):
    def test_counts(self):
        lib = SimpleNamespace(tr_batch_mtp_chain=chain,
                              tr_batch_mtp_step=lambda *args: chain(*args[:5], 1, *args[5:]),
                              tr_batch_mtp_prefill=lambda: None)
        batch = BatchMTP(SimpleNamespace(capacity=128, lib=lib, h=None,
                         _batch_array=lambda x: (ctypes.c_int * len(x))(*x)))
        slots = list(reversed(range(128)))
        proposed = accepted = 0
        for depth in (3, 2, 1):
            rows = batch.step_chain(slots, slots, slots, depth)
            self.assertEqual(rows, [list(range(s, s+1+s%(depth+1))) for s in slots])
            proposed += depth*128
            accepted += sum(s%(depth+1) for s in slots)
            with self.assertRaises(ValueError):
                batch.step_chain(slots, slots, slots[:-1]+[-1], depth)
            self.assertEqual((batch.drafted, batch.accepted), (proposed, accepted))
        lib.tr_batch_mtp_chain = lambda *args: -2
        with self.assertRaises(MemoryError):
            batch.step_chain(slots, slots, slots, 3)
        self.assertEqual((batch.drafted, batch.accepted), (proposed, accepted))
        for depth in (0, 4, 1.0, True):
            with self.assertRaises(ValueError):
                batch.step_chain(slots, slots, slots, depth)


if __name__ == "__main__":
    unittest.main()

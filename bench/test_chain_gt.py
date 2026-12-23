"""Count validation, argument types and the one-token entry of BatchMTP."""
import ctypes
import unittest
from types import SimpleNamespace
from tritrun.batch_mtp import BatchMTP


def make(chain_counts=None):
    calls = []

    def chain(h, n, tokens, slots, pos, depth, rows, counts):
        calls.append(("chain", depth))
        for i in range(n):
            counts[i] = chain_counts[i] if chain_counts else 1
            for j in range(depth+1):
                rows[i*(depth+1)+j] = tokens[i] + j
        return 0

    def step(h, n, tokens, slots, pos, rows, counts):
        calls.append(("step", 1))
        for i in range(n):
            counts[i] = 2
            rows[2*i], rows[2*i+1] = tokens[i], tokens[i]+1
        return 0

    lib = SimpleNamespace(tr_batch_mtp_chain=chain, tr_batch_mtp_step=step,
                          tr_batch_mtp_prefill=lambda: None)
    batch = BatchMTP(SimpleNamespace(capacity=8, lib=lib, h=None,
                     _batch_array=lambda x: (ctypes.c_int * len(x))(*x)))
    return batch, lib, calls


class TestChainGT(unittest.TestCase):
    def test_bad_counts_raise_and_leave_totals(self):
        for depth in (2, 3):
            for bad in (0, -1, depth+2):
                batch, _, _ = make([1, bad])
                with self.assertRaises(RuntimeError):
                    batch.step_chain([5, 6], [0, 1], [1, 1], depth)
                self.assertEqual((batch.drafted, batch.accepted), (0, 0))
            batch, _, _ = make([1, depth+1])
            self.assertEqual(batch.step_chain([5, 6], [0, 1], [1, 1], depth),
                             [[5], list(range(6, 6+depth+1))])

    def test_chain_argtypes(self):
        batch, lib, _ = make()
        batch.step_chain([5], [0], [1], 2)
        p = ctypes.POINTER(ctypes.c_int)
        self.assertEqual(lib.tr_batch_mtp_chain.argtypes,
                         [ctypes.c_void_p, ctypes.c_int, p, p, p, ctypes.c_int, p, p])

    def test_step_is_depth_one(self):
        batch, _, calls = make()
        self.assertEqual(batch.step([5, 9], [0, 1], [1, 1]), [[5, 6], [9, 10]])
        self.assertEqual(calls, [("step", 1)])
        self.assertEqual((batch.drafted, batch.accepted), (2, 2))

    def test_bad_depth_and_rows(self):
        batch, _, calls = make()
        for depth in (None, "2", 2.0, False, 10**400, -1):
            with self.assertRaises(ValueError):
                batch.step_chain([5], [0], [1], depth)
        for args in (([], [], []), ([5]*9, list(range(9)), [1]*9), ([5], [0, 1], [1])):
            with self.assertRaises(ValueError):
                batch.step_chain(*args, 2)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()

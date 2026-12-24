"""Exercise pair validation and ctypes row order without a device."""
import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from bench.pair_equal import prefill
from tritrun.engine import Engine


class PairTest(unittest.TestCase):
    def setUp(self):
        self.e = Engine.__new__(Engine)
        self.e.h = ctypes.c_void_p(73)
        self.e.capacity = 128
        self.fn = Mock(return_value=0)
        self.e.lib = SimpleNamespace(tr_batch_prefill_pair=self.fn)
        self.p = [list(range(128)), list(range(128, 256))]

    def test_groups(self):
        self.assertEqual(self.e.batch_prefill_groups, 1)
        for width in (1, 2):
            query = MagicMock(return_value=width)
            query.__bool__.return_value = False
            self.e.lib.tr_batch_prefill_groups = query
            self.assertEqual(self.e.batch_prefill_groups, width)
            query.assert_called_once_with(self.e.h)
            self.assertEqual(query.argtypes, [ctypes.c_void_p])
            self.assertIs(query.restype, ctypes.c_int)

    def test_boundaries(self):
        self.e.batch_prefill_pair(self.p, [0, 1])
        self.assertEqual(self.fn.call_args.args[4], 0)
        ip = ctypes.POINTER(ctypes.c_int)
        self.assertEqual(self.fn.argtypes, [ctypes.c_void_p, ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, ip])
        self.e.batch_prefill_pair(self.p, [0, 1], 2**31-1)
        self.assertEqual(self.fn.call_args.args[4], 2**31-1)
        self.fn.reset_mock()
        for length in (127, 129):
            with self.assertRaises(ValueError):
                self.e.batch_prefill_pair([[0]*length, self.p[1]], [0, 1])
        self.fn.assert_not_called()

    def test_actual_chunk_sizes(self):
        class Chunk(list):
            def __len__(self):
                return 128

        for bad in (None, Chunk([0]), Chunk([0]*129), [None]*128):
            for rows in ([bad, self.p[1]], [self.p[0], bad]):
                with self.assertRaises(ValueError):
                    self.e.batch_prefill_pair(rows, [0, 1])
        self.fn.assert_not_called()

    def test_stop_after_first_excess_item(self):
        def limited(items):
            yield from items
            self.fail("read beyond first excess item")

        for prompts, slots in (
            (limited(self.p + [self.p[0]]), [0, 1]),
            ([limited(self.p[0] + [0]), self.p[1]], [0, 1]),
            (self.p, limited([0, 1, 2])),
        ):
            with self.assertRaises(ValueError):
                self.e.batch_prefill_pair(prompts, slots)
        self.fn.assert_not_called()

    def test_integer_inputs(self):
        for bad in (False, True, 5e-324, None):
            for slots, pos in (([bad, 2], 0), ([2, bad], 0), ([0, 1], bad)):
                with self.assertRaises(ValueError):
                    self.e.batch_prefill_pair(self.p, slots, pos)
            for i in (0, 1):
                rows = [row.copy() for row in self.p]
                rows[i][-1] = bad
                with self.assertRaises(ValueError):
                    self.e.batch_prefill_pair(rows, [0, 1])
        self.fn.assert_not_called()

    def test_order(self):
        def run(handle, tokens, a, b, pos, out):
            self.assertIs(handle, self.e.h)
            self.assertEqual(list(tokens), list(range(256)))
            self.assertEqual((a, b, pos), (127, 0, 128))
            out[0], out[1] = 13, 17
            return 0
        self.fn.side_effect = run
        self.assertEqual(self.e.batch_prefill_pair(self.p, [127, 0], 128), [13, 17])

    def test_skip(self):
        self.assertIsNone(self.e.batch_prefill_pair(self.p, [0, 1], emit=False))
        self.assertIsNone(self.fn.call_args.args[-1])

    def test_before_init(self):
        del self.e.capacity
        with self.assertRaises(ValueError):
            self.e.batch_prefill_pair(self.p, [0, 1])
        self.fn.assert_not_called()

    def test_benchmark_lengths(self):
        engine = Mock()
        p = self.p[0]
        for prompts in ([], [[], []], [p + [0]] * 2, [p, p * 2]):
            with self.subTest(lengths=list(map(len, prompts))), self.assertRaises(ValueError):
                prefill(engine, prompts, True)
        self.assertEqual(engine.mock_calls, [])

    def test_reject(self):
        for prompts, slots, pos in [(self.p, [0, 0], 0), (self.p, [0, 128], 0),
                                    (self.p, [-1, 0], 0), (self.p, [0, 1], 2**31),
                                    (self.p + self.p[:1], [0, 1], 0),
                                    (self.p, [0, 1, 2], 0), (self.p, [0], 0),
                                    (self.p, [0, 1.0], 0), (self.p, [0, 1], 0.5),
                                    (self.p, [0, 1], -1), (self.p[:1] + [[]], [0, 1], 0),
                                    (self.p[:1], [0, 1], 0), ([[], []], [0, 1], 0)]:
            with self.assertRaises(ValueError):
                self.e.batch_prefill_pair(prompts, slots, pos)
        self.fn.assert_not_called()
        self.fn.return_value = -1
        with self.assertRaises(ValueError):
            self.e.batch_prefill_pair(self.p, [0, 1])


if __name__ == "__main__":
    unittest.main()

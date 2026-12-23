"""Exercise pair validation and ctypes row order without a device."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tritrun.engine import Engine


class PairTest(unittest.TestCase):
    def setUp(self):
        self.e = Engine.__new__(Engine)
        self.e.h = None
        self.e.capacity = 128
        self.fn = Mock(return_value=0)
        self.e.lib = SimpleNamespace(tr_batch_prefill_pair=self.fn)
        self.p = [list(range(128)), list(range(128, 256))]

    def test_independent_positions(self):
        self.e.ctx = 32768
        self.assertFalse(self.e.supports_prefill_at)
        with self.assertRaises(ValueError):
            self.e.batch_prefill_at(self.p, [1, 2], [128, 0])

        def run(_, tokens, slots, positions, count, out):
            self.assertEqual(list(tokens), list(range(256)))
            self.assertEqual(list(slots), [121, 3])
            self.assertEqual(list(positions), [32640, 0])
            self.assertEqual(count, 2)
            if out is not None:
                out[:] = [71, 13]
            return 0

        fn = self.e.lib.tr_batch_prefill_at = Mock(side_effect=run)
        submit = self.e.batch_prefill_at
        for bad in ([], [0], [0, -1], [0, 32641], [0, 2**32]):
            with self.assertRaises(ValueError):
                submit(self.p, [121, 3], bad)
        with self.assertRaises(ValueError):
            submit(self.p, [121, 121], [0, 0])
        fn.assert_not_called()
        self.assertEqual(submit(self.p, [121, 3], [32640, 0]), [71, 13])
        self.assertIsNone(submit(self.p, [121, 3], [32640, 0], False))

    def test_group_capacity(self):
        # Method presence alone cannot distinguish a default build.
        self.assertEqual(self.e.batch_prefill_groups, 1)
        self.e.h = 2**40 + 1
        for width in (1, 2, 4):
            query = Mock(return_value=width)
            self.e.lib.tr_batch_prefill_groups = query
            self.assertEqual(self.e.batch_prefill_groups, width)
            query.assert_called_once_with(self.e.h)

    def test_quad(self):
        prompts = [list(range(i, i+128)) for i in range(0, 512, 128)]
        slots = [127, 9, 0, 64]
        def run(_, tokens, ids, pos, out):
            self.assertEqual(list(tokens), list(range(512)))
            self.assertEqual(list(ids), slots)
            self.assertEqual(pos, 128)
            if out is not None:
                out[:] = slots
            return 0
        fn = self.e.lib.tr_batch_prefill_quad = Mock(side_effect=run)
        for bad in (slots[:3], [1, 2, 3, 1], [1, 2, 3, 128]):
            with self.assertRaises(ValueError):
                self.e.batch_prefill_quad(prompts, bad)
        fn.assert_not_called()
        self.assertEqual(self.e.batch_prefill_quad(prompts, slots, 128), slots)
        self.assertIsNone(self.e.batch_prefill_quad(prompts, slots, 128, False))
        self.assertIsNone(fn.call_args.args[-1])

    def test_order(self):
        def run(_, tokens, a, b, pos, out):
            self.assertEqual(list(tokens), list(range(256)))
            self.assertEqual((a, b, pos), (127, 0, 128))
            out[0], out[1] = 13, 17
            return 0
        self.fn.side_effect = run
        self.assertEqual(self.e.batch_prefill_pair(self.p, [127, 0], 128), [13, 17])

    def test_skip(self):
        self.assertIsNone(self.e.batch_prefill_pair(self.p, [0, 1], emit=False))
        self.assertIsNone(self.fn.call_args.args[-1])

    def test_reject(self):
        for prompts, slots, pos in [(self.p, [0, 0], 0), (self.p, [0, 128], 0),
                                    (self.p, [-1, 0], 0), (self.p, [0, 1], 2**31),
                                    (self.p[:1], [0, 1], 0), ([[], []], [0, 1], 0)]:
            with self.assertRaises(ValueError):
                self.e.batch_prefill_pair(prompts, slots, pos)
        self.fn.assert_not_called()
        self.fn.return_value = -1
        with self.assertRaises(ValueError):
            self.e.batch_prefill_pair(self.p, [0, 1])


if __name__ == "__main__":
    unittest.main()

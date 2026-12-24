"""Check non-final chunk selection and the native prefix interface on CPU."""
import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from tritrun.engine import Engine


class PrefixTest(unittest.TestCase):
    def engine(self, native=True):
        e = Engine.__new__(Engine)
        e.h, e.ctx = 123, 32768
        e.lib = SimpleNamespace(tr_batch_init=Mock(return_value=0), tr_batch_step=Mock(),
                                tr_batch_prefill=Mock(return_value=0))
        if native:
            e.lib.tr_batch_prefill_prefix = MagicMock(return_value=0)
            e.lib.tr_batch_prefill_prefix.__bool__.return_value = False
        e.batch_init(128)
        return e

    def test_native(self):
        e = self.engine()
        self.assertIsNone(e.batch_prefill_prefix([3, 5], 127, 128))
        fn = e.lib.tr_batch_prefill_prefix
        handle, n, tokens, slot, pos = fn.call_args.args
        self.assertEqual((handle, n, list(tokens), slot, pos), (123, 2, [3, 5], 127, 128))
        self.assertEqual(len(fn.argtypes), 5)
        e.lib.tr_batch_prefill.assert_not_called()
        fn.return_value = -1
        with self.assertRaises(ValueError):
            e.batch_prefill_prefix([9], 0)

    def test_single_after_pair(self):
        e = self.engine()
        e.lib.tr_batch_prefill_groups = Mock(return_value=2)
        e.lib.tr_batch_prefill_pair = Mock(return_value=0)
        self.assertEqual(e.batch_prefill_groups, 2)
        e.batch_prefill_pair([[3]*128, [4]*128], [127, 0], emit=False)
        self.assertIsNone(e.lib.tr_batch_prefill_pair.call_args.args[-1])
        with self.assertRaises(ValueError):
            e.batch_prefill_prefix([5]*256, 127, 128)
        e.batch_prefill_prefix([5]*128, 127, 128)
        e.batch_prefill([6], 127, 256)
        e.lib.tr_batch_prefill_pair.assert_called_once()
        e.lib.tr_batch_prefill_prefix.assert_called_once()
        e.lib.tr_batch_prefill.assert_called_once()
        self.assertEqual(e.lib.tr_batch_prefill_prefix.call_args.args[3:], (127, 128))
        self.assertEqual(e.lib.tr_batch_prefill.call_args.args[3:5], (127, 256))

    def test_bounds(self):
        e = self.engine()
        for tokens, slot, pos in (([], 0, 0), ([1]*129, 1, 0), ([1], 128, 0),
                                  ([1], -1, 0), ([1], 0, -1), ([1, 2], 0, 32767), ([-1], 1, 0)):
            with self.assertRaises(ValueError):
                e.batch_prefill_prefix(tokens, slot, pos)
        e.lib.tr_batch_prefill_prefix.assert_not_called()

    def test_older_library(self):
        e = self.engine(False)
        self.assertIsNone(e.batch_prefill_prefix([1], 7))
        self.assertEqual(e.lib.tr_batch_prefill.call_args.args[4], 0)
        e.lib.tr_batch_prefill.assert_called_once()

    def test_exact_boundaries(self):
        e = self.engine()
        fn = e.lib.tr_batch_prefill_prefix
        i = ctypes.c_int
        self.assertEqual(fn.argtypes, [ctypes.c_void_p, i, ctypes.POINTER(i), i, i])
        for n, slot, pos in [(1, 0, 0), (128, 127, e.ctx-128)]:
            self.assertIsNone(e.batch_prefill_prefix([2]*n, slot, pos))
            h, count, ids, s, offset = fn.call_args.args
            self.assertEqual((h, count, list(ids), s, offset), (123, n, [2]*n, slot, pos))
        self.assertEqual(fn.call_count, 2)

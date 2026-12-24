"""Check the draft prefix ABI without a GPU."""
import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from tritrun.batch_mtp import BatchMTP


def engine(prefix=True):
    def emit(handle, n, tokens, slot, position, out):
        out._obj.value = 42
        return 0

    lib = SimpleNamespace(tr_batch_mtp_prefill=Mock(side_effect=emit),
                          tr_batch_mtp_step=Mock())
    if prefix:
        lib.tr_batch_mtp_prefill_prefix = MagicMock(return_value=0)
        lib.tr_batch_mtp_prefill_prefix.__bool__.return_value = False
    return SimpleNamespace(lib=lib, h=1, capacity=128, ctx=32768, _batch_array=tuple)


class DraftPrefix(unittest.TestCase):
    def test_widths_and_final_prediction(self):
        e = engine()
        batch = BatchMTP(e)
        fn = e.lib.tr_batch_mtp_prefill_prefix
        for width in range(1, 129):
            tokens = list(range(width))
            self.assertIsNone(batch.prefill_prefix(tokens, 127, 128))
            fn.assert_called_with(1, width, tuple(tokens), 127, 128)
        e.lib.tr_batch_mtp_prefill.assert_not_called()
        self.assertEqual(batch.prefill([9], 127, 256), 42)
        self.assertEqual(fn.call_count, 128)

    def test_fallback(self):
        e = engine(False)
        batch = BatchMTP(e)
        self.assertIsNone(batch.prefill_prefix([4], 0))
        self.assertEqual(e.lib.tr_batch_mtp_prefill.call_args.args[4], 0)
        self.assertEqual(batch.prefill([8], 0, 1), 42)
        self.assertEqual(e.lib.tr_batch_mtp_prefill.call_count, 2)

    def test_errors(self):
        e = engine()
        batch = BatchMTP(e)
        fn = e.lib.tr_batch_mtp_prefill_prefix
        for width, slot, pos in [(1, -1, 0), (1, 0, -1), (0, 0, 0), (129, 0, 0), (1, 128, 0), (2, 0, e.ctx-1)]:
            with self.assertRaises(ValueError):
                batch.prefill_prefix([1]*width, slot, pos)
        fn.assert_not_called()
        for rc, error in [(-2, MemoryError), (-1, ValueError)]:
            fn.return_value = rc
            with self.assertRaises(error):
                batch.prefill_prefix([1], 0)

    def test_exact_boundaries(self):
        e = engine()
        batch = BatchMTP(e)
        fn = e.lib.tr_batch_mtp_prefill_prefix
        i = ctypes.c_int
        self.assertEqual(fn.argtypes, [ctypes.c_void_p, i, ctypes.POINTER(i), i, i])
        for n, slot, pos in [(1, 0, 0), (128, 127, e.ctx-128)]:
            self.assertIsNone(batch.prefill_prefix([2]*n, slot, pos))
            fn.assert_called_with(1, n, (2,)*n, slot, pos)
        self.assertEqual(fn.call_count, 2)
        e.lib.tr_batch_mtp_prefill.assert_not_called()

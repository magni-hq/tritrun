"""Check the draft prefix ABI without a GPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tritrun.batch_mtp import BatchMTP


def engine(prefix=True):
    def emit(handle, n, tokens, slot, position, out):
        out._obj.value = 42
        return 0

    lib = SimpleNamespace(tr_batch_mtp_prefill=Mock(side_effect=emit),
                          tr_batch_mtp_step=Mock())
    if prefix:
        lib.tr_batch_mtp_prefill_prefix = Mock(return_value=0)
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

    def test_adaptive_reuse_requires_successful_prefix(self):
        e = engine()
        e.lib.tr_batch_mtp_probe = Mock()
        batch = BatchMTP(e, adaptive=True)
        batch.off.update((0, 1))
        prefix = e.lib.tr_batch_mtp_prefill_prefix
        prefix.return_value = -2
        with self.assertRaises(MemoryError):
            batch.prefill_prefix([3], 0)
        self.assertEqual(batch.off, {0, 1})
        self.assertFalse(batch.prefilling)

        prefix.return_value = 0
        batch.prefill_prefix([3], 0)
        self.assertEqual(batch.off, {1})
        self.assertEqual(batch.prefilling, {0})
        e.lib.tr_batch_mtp_prefill.assert_not_called()
        self.assertEqual(batch.prefill([4], 0, 1), 42)
        self.assertEqual((batch.drafted, batch.accepted), (0, 0))

    def test_defer_keeps_other_prompts_pending(self):
        e = engine()
        e.lib.tr_batch_mtp_probe = Mock()
        batch = BatchMTP(e, adaptive=True)
        for width in (8, 32, 64, 128):
            with self.subTest(width=width):
                for slot in range(width):
                    batch.prefill_prefix([3], slot)
                for slot in reversed(range(width)):
                    batch.defer_join(slot)
                    batch.defer_join(slot)
                    self.assertEqual(batch.prefilling, set(range(slot)))

    def test_continuation_does_not_reactivate_retired_history(self):
        e = engine()
        e.lib.tr_batch_mtp_probe = Mock()
        batch = BatchMTP(e, adaptive=True)
        batch.off.update((0, 127))
        batch.prefill_prefix([3], 127, 128)
        self.assertEqual(batch.off, {0, 127})
        batch.prefill_prefix([4], 127, 0)
        self.assertEqual(batch.off, {0})

    def test_fallback(self):
        e = engine(False)
        batch = BatchMTP(e)
        self.assertIsNone(batch.prefill_prefix([4], 0))
        self.assertEqual(batch.prefill([8], 0, 1), 42)
        self.assertEqual(e.lib.tr_batch_mtp_prefill.call_count, 2)

    def test_errors(self):
        e = engine()
        batch = BatchMTP(e)
        fn = e.lib.tr_batch_mtp_prefill_prefix
        for width, slot, pos in [(0, 0, 0), (129, 0, 0), (1, 128, 0), (2, 0, e.ctx-1)]:
            with self.assertRaises(ValueError):
                batch.prefill_prefix([1]*width, slot, pos)
        fn.assert_not_called()
        for rc, error in [(-2, MemoryError), (-1, ValueError)]:
            fn.return_value = rc
            with self.assertRaises(error):
                batch.prefill_prefix([1], 0)

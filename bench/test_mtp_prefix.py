"""Check the draft prefix ABI without a GPU."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

from bench.batch_mtp_equal import check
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

    def test_ragged_depth_three(self):
        prompts = [[i] * n for i, n in enumerate((128, 129, 256, 257, 384, 511, 512, 513))]
        e = engine()
        e.generate = lambda *args: ([42, 43, 44, 45, 46], None)
        e.device_bytes = lambda: 0

        def chain(h, n, ids, slots, positions, depth, rows, counts):
            self.assertEqual(depth, 3)
            self.assertEqual(slots, tuple(range(8)))
            if positions != tuple(map(len, prompts)):
                return -1
            for i in range(n):
                counts[i] = 4
                for j in range(4):
                    rows[4*i+j] = 43+j
            return 0

        e.lib.tr_batch_mtp_chain = Mock(side_effect=chain)
        with redirect_stdout(StringIO()):
            check(e, prompts, 5, 3, prefix=True)
        self.assertEqual(e.lib.tr_batch_mtp_chain.call_count, 2)
        prefix = e.lib.tr_batch_mtp_prefill_prefix
        final = e.lib.tr_batch_mtp_prefill
        self.assertEqual([c.args[1:] for c in prefix.call_args_list], [
            (128, tuple(p[j:j+128]), i, j)
            for i, p in enumerate(prompts) for j in range(0, len(p)-128, 128)])
        self.assertEqual([c.args[1:-1] for c in final.call_args_list], [
            (len(p)-j, tuple(p[j:]), i, j)
            for i, p in enumerate(prompts) for j in [(len(p)-1)//128*128]])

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

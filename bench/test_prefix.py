"""Check non-final chunk selection and the native prefix interface on CPU."""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

from bench.batch_equal import check
from bench.test_ragged_equal import Recorder
from tritrun.engine import Engine


class PrefixTest(unittest.TestCase):
    def engine(self, native=True):
        e = Engine.__new__(Engine)
        e.h, e.ctx = 123, 32768
        e.lib = SimpleNamespace(tr_batch_init=Mock(return_value=0), tr_batch_step=Mock(),
                                tr_batch_prefill=Mock(return_value=0))
        if native:
            e.lib.tr_batch_prefill_prefix = Mock(return_value=0)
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
        e.lib.tr_batch_prefill.assert_called_once()

    def test_last_chunk_always_predicts(self):
        for length in (128, 129, 161, 1024, 8192, 32768):
            e = Recorder()
            e.device_bytes = lambda: 0
            e.predict = lambda history: sum(history[-8:]) % 65521
            e.batch_prefill_prefix = Mock(side_effect=e.batch_prefill)
            e.batch_prefill = Mock(wraps=e.batch_prefill)
            with redirect_stdout(io.StringIO()):
                check(e, 8, length, 1, prefix=True)
            self.assertEqual(e.batch_prefill_prefix.call_count, 8*((length-1)//128))
            self.assertEqual(e.batch_prefill.call_count, 8)
            for slot, call in enumerate(e.batch_prefill.call_args_list):
                tokens, user, pos = call.args
                self.assertEqual((user, pos+len(tokens)), (slot, length))

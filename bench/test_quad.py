"""Host checks for the four-row prefill ABI."""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tritrun.engine import Engine


class QuadTest(unittest.TestCase):
    def setUp(self):
        self.e = Engine.__new__(Engine)
        self.e.h = ctypes.c_void_p(2**40 + 73)
        self.e.capacity = 128
        self.fn = Mock(return_value=0)
        self.e.lib = SimpleNamespace(tr_batch_prefill_quad=self.fn)
        self.rows = [list(range(i, i + 128)) for i in range(0, 512, 128)]
        self.slots = [127, 0, 3, 15]

    def reject(self, *args):
        with self.assertRaises(ValueError):
            self.e.batch_prefill_quad(*args)
        self.fn.assert_not_called()

    def test_short_storage(self):
        class Short(list):
            def __len__(self):
                return 128
        self.reject([Short([2])] + self.rows[1:], self.slots)

    def test_invalid_chunks(self):
        for n in (0, 127, 129):
            for i in range(4):
                rows = self.rows.copy()
                rows[i] = [0] * n
                self.reject(rows, self.slots)
        for bad in (None, self.rows[:3], self.rows + self.rows[:1]):
            self.reject(bad, self.slots)

    def test_indices(self):
        for bad in (True, False, 0.0, None, -1, 2**31):
            self.reject(self.rows, self.slots, bad)
            for i in range(4):
                slots = self.slots.copy()
                slots[i] = bad
                self.reject(self.rows, slots)
                rows = [row.copy() for row in self.rows]
                rows[i][-1] = bad
                self.reject(rows, self.slots)
        for bad in (None, [0, 1, 2, 2], [1, 2, 3, 128], self.slots[:3]):
            self.reject(self.rows, bad)
        del self.e.capacity
        self.reject(self.rows, self.slots)

    def test_bounded(self):
        def limited(items):
            yield from items
            self.fail("read beyond first excess item")
        self.reject(limited(self.rows + self.rows[:1]), self.slots)
        self.reject(self.rows, limited(self.slots + [2]))
        self.reject(self.rows[:3] + [limited(range(129))], self.slots)

    def test_snapshot(self):
        self.rows[-1][-1] = 2**31 - 1
        rows = (iter(row) for row in self.rows)
        self.assertEqual(self.e.batch_prefill_quad(rows, iter(self.slots), 2**31 - 1), [0] * 4)
        h, tokens, slots, pos, out = self.fn.call_args.args
        self.assertIs(h, self.e.h)
        self.assertEqual(list(tokens), sum(self.rows, []))
        self.assertEqual(list(slots), self.slots)
        self.assertEqual(pos, 2**31 - 1)
        self.assertEqual(len(out), 4)
        ip = ctypes.POINTER(ctypes.c_int)
        self.assertEqual(self.fn.argtypes, [ctypes.c_void_p, ip, ip, ctypes.c_int, ip])

    def test_reused_buffer(self):
        def prompts():
            buf = []
            for row in self.rows:
                buf[:] = row
                yield buf

        self.e.batch_prefill_quad(prompts(), self.slots)
        self.assertEqual(list(self.fn.call_args.args[1]), list(range(512)))

    def test_native(self):
        ip = ctypes.POINTER(ctypes.c_int)
        calls = []

        @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ip, ip, ctypes.c_int, ip)
        def run(handle, tokens, slots, pos, out):
            calls.append((handle, tokens[:512], slots[:4], pos, bool(out)))
            if out:
                for i in range(4):
                    out[i] = 7 + i
            return 0

        self.e.lib.tr_batch_prefill_quad = run
        for emit in (True, False):
            result = self.e.batch_prefill_quad(self.rows, self.slots, 128, emit)
            self.assertEqual(result, [7, 8, 9, 10] if emit else None)
            self.assertEqual(calls[-1], (self.e.h.value, list(range(512)), self.slots, 128, emit))

    def test_native_rejection(self):
        self.fn.return_value = -1
        with self.assertRaises(ValueError):
            self.e.batch_prefill_quad(self.rows, self.slots)
        self.fn.assert_called_once()

    def test_missing_native_symbol(self):
        del self.e.lib.tr_batch_prefill_quad
        self.reject(self.rows, self.slots)

    def test_width_requires_native_entry_point(self):
        self.e.lib.tr_batch_prefill_groups = Mock(return_value=4)
        self.assertEqual(self.e.batch_prefill_groups, 4)
        del self.e.lib.tr_batch_prefill_quad
        with self.assertRaises(ValueError):
            _ = self.e.batch_prefill_groups

    def test_first_excess_prompt_is_never_opened(self):
        class Extra:
            def __iter__(self):
                raise AssertionError("read fifth prompt")
        self.reject(self.rows + [Extra()], self.slots)

    def test_duplicate_extra_slot_and_first_slot_bounds(self):
        self.reject(self.rows, self.slots + [self.slots[-1]])
        self.reject(self.rows, [128, 1, 2, 3])

    def test_default_position_and_width_query(self):
        self.e.batch_prefill_quad(self.rows, self.slots)
        self.assertEqual(self.fn.call_args.args[3], 0)
        del self.e.lib.tr_batch_prefill_quad
        for width in (1, 2):
            query = Mock(return_value=width)
            self.e.lib.tr_batch_prefill_groups = query
            self.assertEqual(self.e.batch_prefill_groups, width)
            query.assert_called_once_with(self.e.h)

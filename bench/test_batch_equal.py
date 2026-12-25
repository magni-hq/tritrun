"""Host-only checks for the fixed-width parity sweep."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock

from bench.batch_equal import check
from bench.test_ragged_equal import Recorder


class FixedSweep(unittest.TestCase):
    def test_context_boundaries_and_reference_reuse(self):
        e = Recorder()
        e.predict = lambda history: sum(history[-8:]) % 65521
        e.device_bytes = lambda: 0
        e.generate = Mock(wraps=e.generate)
        refs = {}
        output = io.StringIO()
        with redirect_stdout(output):
            for length in (1024, 8192, 32768):
                for users in (8, 32):
                    check(e, users, length, 3, refs)
                    self.assertEqual(e.calls[-1][1], [length + 1] * users)
        self.assertEqual(e.generate.call_count, 3 * 32)
        rows = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["actual"], row["reference"])

    def test_short_reference(self):
        e = Recorder()
        e.generate = lambda *args: ([1], {})
        with self.assertRaisesRegex(ValueError, "short reference"):
            check(e, 8, 1024, 3)

    def test_missing_decode_row(self):
        e = Recorder()
        e.batch_step = lambda *args: [1] * 7
        with self.assertRaisesRegex(ValueError, "row count"):
            check(e, 8, 1024, 3)


class PrefixSweep(unittest.TestCase):
    def test_only_nonfinal_chunks_skip_projection(self):
        for length in (127, 128, 129, 256, 257, 1024):
            e = Recorder()
            e.device_bytes = lambda: 0
            e.batch_prefix = Mock(side_effect=e.batch_prefill)
            with redirect_stdout(io.StringIO()):
                check(e, 8, length, 4, skip_prefix=True)
            self.assertEqual(e.batch_prefix.call_count, 8*((length-1)//128))
            for call in e.batch_prefix.call_args_list:
                tokens, slot, pos = call.args
                self.assertLess(pos+len(tokens), length)
                self.assertEqual(len(tokens), 128)

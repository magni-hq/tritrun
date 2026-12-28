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

    def test_solo_results_belong_to_one_engine(self):
        class Alternate(Recorder):
            # Equal wrappers may own different native engines.
            def __eq__(self, other):
                return isinstance(other, Alternate)

        stock, candidate = Alternate(), Alternate()
        stock.device_bytes = candidate.device_bytes = lambda: 0
        candidate.generate = Mock(return_value=([-123, -123], {}))
        cache = {}
        with redirect_stdout(io.StringIO()):
            check(stock, 8, 64, 2, cache)
            with self.assertRaisesRegex(SystemExit, "greedy mismatch"):
                check(candidate, 8, 64, 2, cache)
        self.assertEqual(candidate.generate.call_count, 8)

    def test_cache_does_not_retain_engine(self):
        import gc
        import weakref

        engine = Recorder()
        engine.device_bytes = lambda: 0
        owner = weakref.ref(engine)
        cache = {}
        with redirect_stdout(io.StringIO()):
            check(engine, 8, 64, 2, cache)
        del engine
        gc.collect()
        self.assertIsNone(owner())

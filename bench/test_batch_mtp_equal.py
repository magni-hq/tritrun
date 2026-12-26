import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from bench.batch_mtp_equal import check


class InputTests(unittest.TestCase):
    def test_invalid_wave_before_engine_access(self):
        for prompts, depth in (([], 1), ([[]], 1), ([[1], []], 1),
                               ([[1]], -1), ([[1]], 0), ([[1]], 4), ([[1]], True)):
            with self.subTest(prompts=prompts, depth=depth):
                with self.assertRaises(ValueError):
                    check(None, prompts, 3, depth)

    def test_short_request(self):
        with self.assertRaises(ValueError):
            check(None, [[1]], 1)


class AccountingTests(unittest.TestCase):
    @patch("bench.batch_mtp_equal.BatchMTP")
    def run_wave(self, drafted, accepted, batch, rows=None):
        engine = Mock()
        engine.generate.return_value = ([1, 2, 3, 4, 5, 6], {})
        engine.batch_step.return_value = [6]
        engine.device_bytes.return_value = 0
        b = batch.return_value
        b.prefill.return_value = 1
        if rows is None:
            rows = [[[2]], [[3, 4, 5]]]
        b.step_chain.side_effect = [ValueError(), *rows]
        b.drafted, b.accepted = drafted, accepted
        output = io.StringIO()
        with redirect_stdout(output):
            check(engine, [[7]], 6, 3)
        return json.loads(output.getvalue())

    def test_rejected_suffix_and_plain_tail(self):
        row = self.run_wave(6, 2)
        self.assertEqual(row["by_depth"], [1, 0, 0, 2])
        self.assertEqual(row["kept"], [0, 0, 0, 2])
        self.assertEqual(row["acceptance_rate"], 2/6)

    def test_bad_counts_despite_equal_tokens(self):
        for drafted, accepted in ((5, 2), (6, 1), (6.0, 2), (6, 2.0)):
            with self.subTest(drafted=drafted, accepted=accepted):
                with self.assertRaisesRegex(AssertionError, "draft accounting"):
                    self.run_wave(drafted, accepted)

    def test_malformed_rows(self):
        for rows in ([], [[]], [[2], [2]], [[2, 3, 4, 5, 6]]):
            with self.subTest(rows=rows), self.assertRaisesRegex(AssertionError, "verified rows"):
                self.run_wave(6, 2, rows=[rows])

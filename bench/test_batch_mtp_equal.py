import io
import json
import runpy
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, mock_open, patch

from bench.batch_mtp_equal import check


class InputTests(unittest.TestCase):
    def test_invalid_wave_before_engine_access(self):
        for prompts, depth in (([], 1), ([[]], 1), ([[1], []], 1),
                               ([[1]], -1), ([[1]], 0), ([[1]], 4), ([[1]], True), ([[1]], 1.0)):
            with self.subTest(prompts=prompts, depth=depth):
                with self.assertRaises(ValueError):
                    check(None, prompts, 3, depth)

    def test_short_request(self):
        with self.assertRaises(ValueError):
            check(None, [[1]], 2)

    def test_cli_user_bounds(self):
        for users in (["0", "8"], ["8", "0"], ["-1"], ["1"]):
            error = io.StringIO()
            argv = ["batch_mtp_equal", "model", "traffic", *users]
            with self.subTest(users=users), patch("sys.argv", argv), redirect_stderr(error), \
                    patch("builtins.open", mock_open(read_data='{"ids": []}\n' * 8)), \
                    self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(Path(__file__).with_name("batch_mtp_equal.py")), run_name="__main__")
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("nonempty prompts" if users == ["1"] else "at least one user", error.getvalue())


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

    @patch("bench.batch_mtp_equal.BatchMTP")
    def test_shortest_wave_and_mixed_row_bounds(self, batch):
        engine = Mock()
        engine.generate.return_value = ([1, 2, 3], {})
        engine.device_bytes.return_value = 0
        b = batch.return_value
        b.prefill.return_value = 1
        b.drafted = b.accepted = 2
        for bad in ([], [2, 3, 4]):
            for rows in ([bad, [2, 3]], [[2, 3], bad]):
                b.step_chain.side_effect = [ValueError(), rows]
                with self.subTest(rows=rows), self.assertRaisesRegex(AssertionError, "verified rows"):
                    check(engine, [[7], [8]], 3)
        b.step_chain.reset_mock()
        b.step_chain.side_effect = [ValueError(), [[2, 3], [2, 3]]]
        output = io.StringIO()
        with redirect_stdout(output):
            check(engine, [[7], [8]], 3)
        self.assertEqual(b.step_chain.call_count, 2)
        self.assertEqual(json.loads(output.getvalue())["acceptance_rate"], 1)

    def test_rejected_suffix_and_plain_tail(self):
        row = self.run_wave(6, 2)
        self.assertEqual(row["by_depth"], [1, 0, 0, 2])
        self.assertEqual(row["kept"], [0, 0, 0, 2])
        self.assertEqual(row["acceptance_rate"], 2/6)

    def test_bad_counts_despite_equal_tokens(self):
        for drafted, accepted in ((5, 2), (7, 2), (6, 3), (6, 1), (6.0, 2), (6, 2.0)):
            with self.subTest(drafted=drafted, accepted=accepted):
                with self.assertRaisesRegex(AssertionError, "draft accounting"):
                    self.run_wave(drafted, accepted)

    def test_inconsistent_verified_length(self):
        # A binding can report the same wrong count in both its row view
        # and its counters. Check the total against the actual IDs consumed.
        for reported in (2, 4):
            class Row(list):
                def __len__(self):
                    return reported

            with self.subTest(reported=reported), self.assertRaisesRegex(AssertionError, "draft accounting"):
                self.run_wave(6, reported - 1, rows=[[[2]], [Row([3, 4, 5])]])

    def test_malformed_rows(self):
        for rows in ([], [[]], [[2], [2]], [[2, 3, 4, 5, 6]]):
            with self.subTest(rows=rows), self.assertRaisesRegex(AssertionError, "verified rows"):
                self.run_wave(6, 2, rows=[rows])

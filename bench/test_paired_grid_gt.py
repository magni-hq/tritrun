"""Boundary tests for the paired grid capacity, native IDs and TR_LOWVRAM parsing."""
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from bench.paired_grid import check, main
from bench.test_paired_grid import Fixture


class NegativeIds(Fixture):
    def batch_step_with_logits(self, tokens, slots, positions):
        ids, scores = super().batch_step_with_logits(tokens, slots, positions)
        return [-1] * len(ids), scores


class GridBoundaryTest(unittest.TestCase):
    def test_capacity_bounds(self):
        for n in (8, 15, 129):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "need 16..128 slots"):
                check(Fixture(None, 16), n)
        check(Fixture(None, 16), 16)

    def test_negative_native_ids(self):
        with self.assertRaisesRegex(AssertionError, "invalid greedy IDs"):
            check(NegativeIds(None, 16), 16)

    def run_main(self, env, args):
        with patch.dict(os.environ, env, clear=True), patch("bench.paired_grid.Engine") as load, \
                patch("bench.paired_grid.check") as run, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            try:
                main(["model"] + args)
            except SystemExit as exc:
                self.assertEqual(exc.code, 2)
                load.assert_not_called()
                run.assert_not_called()
                return False
            run.assert_called_once()
            return True

    def test_lowvram_values(self):
        base = {"TR_BATCH_EXACT": "1"}
        accepted = (("-1", "32"), ("+16", "16"), ("2", "16"), ("15", "16"), (" 16\n", "16"), ("1", "32"))
        refused = (("", "16"), (" 16", "16"), ("16 ", "16"), ("-1", "33"), ("2", "17"), ("+16", "17"))
        for raw, slots in accepted:
            with self.subTest(raw=raw, slots=slots):
                self.assertTrue(self.run_main(dict(base, TR_LOWVRAM=raw), ["--slots", slots]))
        for raw, slots in refused:
            with self.subTest(raw=raw, slots=slots):
                self.assertFalse(self.run_main(dict(base, TR_LOWVRAM=raw), ["--slots", slots]))

    def test_ctx_floor_without_lowvram(self):
        env = {"TR_BATCH_EXACT": "1"}
        self.assertFalse(self.run_main(env, ["--ctx", "15", "--slots", "16"]))
        self.assertTrue(self.run_main(env, ["--ctx", "16", "--slots", "16"]))


if __name__ == "__main__":
    unittest.main()

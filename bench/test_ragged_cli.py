import io
import json
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from bench import ragged_equal
from bench.test_ragged_equal import Recorder


class RaggedCLI(unittest.TestCase):
    def test_script_defaults_and_flushing(self):
        recorder = Recorder()
        recorder.batch_init = Mock()
        stream = io.StringIO()
        output = Mock(wraps=stream)
        with patch("tritrun.engine.Engine", return_value=recorder), redirect_stdout(output), \
                patch("sys.argv", [ragged_equal.__file__, "model"]):
            runpy.run_path(ragged_equal.__file__, run_name="__main__")
        recorder.batch_init.assert_called_once_with(8)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([(r["mixed"], r["slots"][-1]) for r in rows],
                         [(False, 0), (True, 0)])
        self.assertEqual(output.flush.call_count, 2)

    def test_invalid_tail_slot_before_generation(self):
        for mixed, slot in [(True, -1), (True, 8), (False, 1)]:
            with self.subTest(mixed=mixed, slot=slot), self.assertRaisesRegex(ValueError, "tail_slot"):
                ragged_equal.check(None, 8, mixed=mixed, tail_slot=slot)

    def test_requested_width_once_per_mode(self):
        for users, widths in [(8, [8]), (31, [8, 16, 31]), (128, [8, 16, 32, 64, 128])]:
            with self.subTest(users=users), patch.object(ragged_equal, "Engine") as engine:
                recorder = Recorder()
                recorder.batch_init = Mock()
                engine.return_value = recorder
                out = io.StringIO()
                with redirect_stdout(out):
                    ragged_equal.main(["model", "--users", str(users), "--prefix", "1024"])
                recorder.batch_init.assert_called_once_with(users)
                rows = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual([(r["users"], r["mixed"]) for r in rows],
                                 [(n, mixed) for n in widths for mixed in (False, True)])
                for row in rows:
                    self.assertTrue(row["equal"])
                    if row["mixed"]:
                        n = row["users"]
                        self.assertEqual(row["lengths"][-1], 1024 + 129 - n)
                        self.assertEqual(row["step_widths"], [128, n, n, n, 1])

    def test_full_rotation(self):
        recorder = Recorder()
        recorder.batch_init = Mock()
        out = io.StringIO()
        with patch.object(ragged_equal, "Engine", return_value=recorder), redirect_stdout(out):
            ragged_equal.main(["model", "--users", "13", "--full-rotation"])
        calls = iter(recorder.calls)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([(r["users"], r["mixed"]) for r in rows],
                         [(8, False), (8, True), (13, False), (13, True)])
        for row in rows:
            n = row["users"]
            widths = [128] + [n]*n + [1] if row["mixed"] else [n]*n
            self.assertEqual(row["step_widths"], widths)
            batches = [next(calls)[0] for _ in widths]
            decode = batches[1:-1] if row["mixed"] else batches
            self.assertEqual({pair for slots in decode for pair in enumerate(slots)},
                             {(i, j) for i in range(n) for j in range(n)})
        self.assertIsNone(next(calls, None))

    def test_tail_slot_only_at_requested_mixed_width(self):
        recorder = Recorder()
        recorder.batch_init = Mock()
        out = io.StringIO()
        with patch.object(ragged_equal, "Engine", return_value=recorder), redirect_stdout(out):
            ragged_equal.main(["model", "--users", "13", "--tail-slot", "12"])
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["slots"][-1] for r in rows], [0, 0, 0, 12])
        slots = rows[-1]["slots"]
        self.assertEqual(sorted(slots), list(range(13)))
        owners, positions = recorder.calls[-5]
        self.assertEqual(owners, slots[:-1] + [12]*116)
        self.assertEqual(positions[12:], list(range(128, 244)))

    def test_mismatch_reports_physical_tail_slot(self):
        recorder = Recorder()
        step = recorder.batch_step

        def corrupt_tail(*args):
            ids = step(*args)
            ids[-1] += 1
            return ids

        recorder.batch_step = corrupt_tail
        with self.assertRaises(AssertionError) as error:
            ragged_equal.check(recorder, 8, mixed=True, tail_slot=4)
        self.assertEqual(error.exception.args[0]["slot"], 4)
        self.assertEqual(error.exception.args[0]["position"], 248)

    def test_reject_before_loading_model(self):
        with patch.object(ragged_equal, "Engine") as engine, redirect_stderr(io.StringIO()):
            for users in ("7", "129"):
                with self.assertRaises(SystemExit) as error:
                    ragged_equal.main(["model", "--users", users])
                self.assertEqual(error.exception.code, 2)
            for slot in ("-1", "8"):
                with self.assertRaises(SystemExit) as error:
                    ragged_equal.main(["model", "--users", "8", "--tail-slot", slot])
                self.assertEqual(error.exception.code, 2)
            engine.assert_not_called()

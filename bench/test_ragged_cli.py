import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from bench import ragged_equal
from bench.test_ragged_equal import Recorder


class RaggedCLI(unittest.TestCase):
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

    def test_reject_before_loading_model(self):
        with patch.object(ragged_equal, "Engine") as engine, redirect_stderr(io.StringIO()):
            for users in ("7", "129"):
                with self.assertRaises(SystemExit) as error:
                    ragged_equal.main(["model", "--users", users])
                self.assertEqual(error.exception.code, 2)
            engine.assert_not_called()

"""CPU scheduling tests. No inference or CUDA arithmetic."""
import unittest
from bench.ragged_equal import check


class Recorder:
    def __init__(self):
        self.tok = self
        self.history = {}
        self.calls = []

    @staticmethod
    def encode(text):
        return list(text.encode())

    @staticmethod
    def predict(history):
        return sum((i+1)*x for i, x in enumerate(history)) % 65521

    def generate(self, tokens, steps, drafts, eos):
        history = list(tokens)
        for _ in range(steps):
            history.append(self.predict(history))
        return history[-steps:], {}

    def batch_prefill(self, tokens, slot, position):
        if not position:
            self.history[slot] = []
        history = self.history[slot]
        if len(history) != position:
            raise ValueError("wrong position")
        history.extend(tokens)
        return self.predict(history)

    def batch_step(self, tokens, slots, positions):
        self.calls.append((slots, positions))
        return [self.batch_prefill([t], s, p) for t, s, p in zip(tokens, slots, positions)]


class Scheduling(unittest.TestCase):
    def test_decode_and_recycle(self):
        e = Recorder()
        for n in (8, 16, 32, 64, 128):
            e.calls.clear()
            row = check(e, n)
            self.assertTrue(row["equal"])
            self.assertEqual(row["step_widths"], [n]*4)
            self.assertEqual(len(set(e.calls[0][1])), n)
            self.assertNotEqual(e.calls[0][0], e.calls[1][0])

    def test_mixed_and_catchup(self):
        e = Recorder()
        row = check(e, 32, mixed=True, prefix=1024)
        self.assertEqual(row["step_widths"], [128, 32, 32, 32, 1])
        self.assertEqual(e.calls[0][0][-97:], [0]*97)
        self.assertEqual(e.calls[0][1][-97:], list(range(1024, 1121)))
        self.assertTrue(row["equal"])

    def test_bad_last_prompt_prediction(self):
        class Broken(Recorder):
            def batch_step(self, *args):
                tokens = super().batch_step(*args)
                tokens[-1] += 1
                return tokens
        with self.assertRaisesRegex(AssertionError, "output_index"):
            check(Broken(), 8, mixed=True)

    def test_mixed_interior_rows(self):
        class Broken(Recorder):
            def batch_step(self, tokens, slots, positions):
                predictions = super().batch_step(tokens, slots, positions)
                if len(self.calls) == 1:
                    predictions[self.bad_row] += self.delta
                return predictions

        for users in (8, 16, 32, 64):
            for offset in (0, (128-users)//2, 127-users):
                with self.subTest(users=users, offset=offset):
                    e = Broken()
                    e.bad_row = users-1 + offset
                    e.delta = -1 if offset == 0 else 1
                    with self.assertRaises(AssertionError) as failure:
                        check(e, users, mixed=True, prefix=256)
                    detail = failure.exception.args[0]
                    self.assertEqual(detail["users"], users)
                    self.assertIs(detail["mixed"], True)
                    self.assertEqual(detail["slot"], 0)
                    self.assertEqual(detail["position"], 256 + offset)
                    self.assertEqual(detail["actual"], detail["expected"] + e.delta)

    def test_mixed_replay_cost(self):
        class Counted(Recorder):
            def __init__(self):
                super().__init__()
                self.generated = 0
                self.consumed = 0
                self.prefills = []

            def generate(self, *args):
                self.generated += 1
                return super().generate(*args)

            def batch_prefill(self, tokens, slot, position):
                self.consumed += len(tokens)
                self.prefills.append((slot, position, len(tokens)))
                return super().batch_prefill(tokens, slot, position)

        for mixed in (False, True):
            engine = Counted()
            row = check(engine, 8, mixed=mixed, prefix=1024)
            self.assertTrue(row["equal"])
            self.assertEqual(engine.generated, 8)
            if mixed:
                chunks = [(7, pos, 128) for pos in range(0, 1024, 128)]
                tail = [(7, pos, 1) for pos in range(1024, 1144)]
                self.assertEqual(engine.prefills[:129], chunks + tail + [(7, 0, 1)])
            replay = row["lengths"][-1] - 1 if mixed else 0
            self.assertEqual(engine.consumed, sum(row["lengths"]) + 8*4 + replay)

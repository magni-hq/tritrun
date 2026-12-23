"""Check native call boundaries, slot routing and prompt-tail outputs."""
import unittest
from unittest.mock import Mock

from bench.pair_equal import decode, prefill


class GridTest(unittest.TestCase):
    def test_one_call_per_position(self):
        for n in (8, 32, 64, 128):
            with self.subTest(users=n):
                engine = Mock()
                calls = []

                def step(tokens, slots, positions):
                    self.assertEqual(slots, list(range(n))[::(-1 if len(calls) % 2 else 1)])
                    self.assertEqual(tokens, [i + len(calls) for i in slots])
                    self.assertEqual(positions, [1024 + len(calls)] * n)
                    calls.append(len(tokens))
                    return [t + 1 for t in tokens]

                engine.batch_step.side_effect = step
                actual = decode(engine, list(range(n)))
                self.assertEqual(calls, [n] * 255)
                self.assertEqual(actual, [list(range(i, i+256)) for i in range(n)])

    def test_missing_token(self):
        engine = Mock()
        engine.batch_step.return_value = [0] * 7
        with self.assertRaises(RuntimeError):
            decode(engine, list(range(8)))

    def test_pair_boundaries(self):
        engine = Mock()
        prompts = [[i * 1024 + j for j in range(1024)] for i in range(8)]
        calls = []

        def pair(chunks, slots, pos, emit):
            i = 2 * (len(calls) // 8)
            self.assertEqual(slots, [i+1, i])
            self.assertEqual(pos, (len(calls) % 8) * 128)
            self.assertEqual(chunks, [prompts[s][pos:pos+128] for s in slots])
            self.assertEqual(emit, pos == 896)
            calls.append(pos)
            return slots if emit else None

        engine.batch_prefill_pair.side_effect = pair
        ids, _ = prefill(engine, prompts, True)
        self.assertEqual(ids, list(range(8)))
        self.assertEqual(len(calls), 32)


if __name__ == "__main__":
    unittest.main()

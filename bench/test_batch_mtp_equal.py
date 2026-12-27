"""Audit proposal and acceptance counts independently of token parity."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from bench.batch_mtp_equal import check


class Stream:
    def __init__(self, engine):
        self.drafted = self.accepted = 0

    def generate(self, prompt, n, *_):
        return list(range(prompt[0], prompt[0]+n)), {}

    def prefill(self, tokens, slot, pos):
        return tokens[0]

    def step_chain(self, ids, slots, positions, depth):
        if any(pos != tok-slot+1 for tok, slot, pos in zip(ids, slots, positions)):
            raise ValueError("stale row")
        self.drafted += depth * len(slots)
        rows = []
        for tok, slot in zip(ids, slots):
            accepted = depth if slot % 2 else 0
            self.accepted += accepted
            rows.append(list(range(tok+1, tok+2+accepted)))
        return rows

    def batch_step(self, ids, slots, positions):
        return [x+1 for x in ids]

    def device_bytes(self):
        return 0


class DraftCounts(unittest.TestCase):
    def run_streams(self, users, depth, fault=None):
        stream = Stream(None)
        if fault:
            setattr(stream, fault, 1)
        out = io.StringIO()
        with patch("bench.batch_mtp_equal.BatchMTP", return_value=stream), redirect_stdout(out):
            check(stream, [[i] for i in range(users)], 8, depth)
        return json.loads(out.getvalue())

    def test_mixed_acceptance(self):
        # Seven decode tokens. Rejections run down to a final plain step.
        for depth, rejected, accepted in [(1, 6, 3), (2, 11, 4), (3, 15, 5)]:
            for users in (8, 32, 64, 128):
                row = self.run_streams(users, depth)
                self.assertEqual(row["draft_n"], users//2 * (rejected+accepted))
                self.assertEqual(row["draft_n_accepted"], users//2 * accepted)
                self.assertEqual(row["draft_accept_rate"], accepted/(rejected+accepted))

    def test_bad_counters_with_equal_tokens(self):
        for fault in ("drafted", "accepted"):
            with self.assertRaisesRegex(AssertionError, "draft counters"):
                self.run_streams(8, 3, fault)

    def test_no_proposals(self):
        for users, tokens in [(0, 8), (8, 1), (8, 2)]:
            with self.assertRaises(ValueError):
                check(Stream(None), [[i] for i in range(users)], tokens)

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            check(Stream(None), [[0], []], 8)

    def test_missing_tail(self):
        with patch.object(Stream, "batch_step", return_value=[]):
            with self.assertRaisesRegex(AssertionError, "invalid verified rows"):
                self.run_streams(8, 3)

    def test_empty_row(self):
        with patch.object(Stream, "step_chain", side_effect=[ValueError(), [[]] * 8]):
            with self.assertRaisesRegex(AssertionError, "row length"):
                self.run_streams(8, 3)

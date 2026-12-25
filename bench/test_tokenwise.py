"""Exercise the mixed decode checker without a GPU."""
import ctypes
from unittest.mock import Mock

import numpy as np
import pytest

from bench.tokenwise import check


class Recorder:
    def __init__(self, fault=None):
        self.lib = Mock()
        self.lib.tr_vocab.return_value = 512
        self.h = 42
        self.history = {}
        self.calls = []
        self.fault = fault

    def batch_step_with_logits(self, tokens, slots, positions, *, tokenwise):
        self.calls.append((tokenwise, slots, positions, tokens))
        rows = []
        for token, slot, pos in zip(tokens, slots, positions, strict=True):
            if pos == 0:
                self.history[slot] = []
            history = self.history[slot]
            assert len(history) == pos
            history.append(token)
            rows.append([token, slot, sum(history)])
        ids = list(tokens)
        logits = np.zeros((len(rows), 512), dtype=np.float32)
        logits[:, :3] = rows
        # Tied maxima let the ID drift tests isolate a change in tie breaking.
        for delta in (-1, 0, 1):
            logits[np.arange(len(ids)), np.asarray(ids) + delta] = 32000
        if tokenwise and len(tokens) == 120 and positions[0] == 9:
            if self.fault == "bits":
                logits[0, 0] = np.nextafter(logits[0, 0], np.float32(0))
            if self.fault == "id":
                ids[-1] += 1
            if self.fault == "lower":
                ids[-1] -= 1
            if self.fault == "nan":
                logits[-1, -1] = np.nan
        return ids, logits


def test_compare_with_single_calls_and_reversed_followup(capsys):
    engine = Recorder()
    check(engine)
    assert capsys.readouterr().out.splitlines() == [
        f"width {w} matched individual decode calls" for w in (8, 32, 64, 128)
    ]
    calls = iter(engine.calls)
    for width in (8, 32, 64, 128):
        for repeat in ([1, 2, 7, 8] if width == 8 else [1, 2, 8, 9, width - 1, width]):
            n = width - repeat
            slots = tuple(range(n)) + (n,) * repeat
            positions = (0,) * n + tuple(range(repeat))
            follow = tuple(range(n, -1, -1))
            after = (repeat,) + (1,) * n
            tokens = tuple(range(73, 73 + n)) + tuple(range(19, 19 + repeat))
            next_tokens = tuple(range(205 + n, 204, -1))
            prefix = []
            if repeat == 1:
                positions = tuple(range(7, -1, -1)) + (0,) * (width - 8)
                after = tuple(p + 1 for p in reversed(positions))
                prefix = [(False, (s,), (j,), (tokens[s] + j + 1,))
                          for s in range(7) for j in range(7 - s)]
                assert [next(calls) for _ in prefix] == prefix
            for s, p, t in zip(slots + follow, positions + after, tokens + next_tokens, strict=True):
                assert next(calls) == (False, (s,), (p,), (t,))
            assert [next(calls) for _ in prefix] == prefix
            assert next(calls) == (True, slots, positions, tokens)
            assert next(calls) == (True, follow, after, next_tokens)
    assert not list(calls)


@pytest.mark.parametrize("fault,row,ids", [("bits", 128, "324,324"), ("id", 247, "205,206"), ("lower", 247, "205,204")])
def test_followup_drift(fault, row, ids):
    with pytest.raises(AssertionError, match=f"width=128 repeat=9 row={row} ids={ids}$"):
        check(Recorder(fault), [128])


def test_reject_nonfinite_followup():
    with pytest.raises(ValueError, match="invalid result"):
        check(Recorder("nan"), [128])


@pytest.mark.parametrize("fault", ["ids", "rank", "rows", "dtype", "extra_id", "cube", "extra_row", "half"])
def test_invalid_result_shape(fault):
    class Broken(Recorder):
        def batch_step_with_logits(self, *args, **kwargs):
            ids, scores = super().batch_step_with_logits(*args, **kwargs)
            if fault == "ids":
                return ids[:-1], scores
            if fault == "rank":
                return ids, scores[:, 0]
            if fault == "rows":
                return ids, scores[:-1]
            if fault == "extra_id":
                return ids + [1], scores
            if fault == "cube":
                return ids, scores[:, :, None]
            if fault == "extra_row":
                return ids, scores.repeat(2, axis=0)
            if fault == "half":
                return ids, scores.astype(np.float16)
            return ids, scores.astype(np.float64)

    with pytest.raises(ValueError, match="invalid result"):
        check(Broken(), [8])


def test_cli(monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path

    engine = Recorder()
    engine.batch_init = Mock()
    create = Mock(return_value=engine)
    monkeypatch.setattr("tritrun.engine.Engine", create)
    path = Path(__file__).with_name("tokenwise.py")
    monkeypatch.setattr(sys, "argv", [str(path), "example.gguf"])
    runpy.run_path(str(path), run_name="__main__")
    create.assert_called_once_with("example.gguf", ctx=512, mtp=False)
    engine.batch_init.assert_called_once_with(128)
    assert capsys.readouterr().out.splitlines() == [
        f"width {w} matched individual decode calls" for w in (8, 32, 64, 128)
    ]


@pytest.mark.parametrize("width", [8, 32, 64, 128])
def test_last_slot_drift_at_full_occupancy(width):
    class Broken(Recorder):
        def batch_step_with_logits(self, tokens, slots, positions, *, tokenwise):
            ids, scores = super().batch_step_with_logits(tokens, slots, positions, tokenwise=tokenwise)
            if tokenwise and len(set(slots)) == width and slots[0] == 0:
                scores[-1, -1] = 1
            return ids, scores

    with pytest.raises(AssertionError, match=f"width={width} repeat=1 row={width - 1} "):
        check(Broken(), [width])


@pytest.mark.parametrize("fault", ["empty", "truncated", "negative", "outside", "wrong_max"])
def test_invalid_even_when_both_routes_agree(fault):
    class Broken(Recorder):
        def batch_step_with_logits(self, *args, **kwargs):
            ids, scores = super().batch_step_with_logits(*args, **kwargs)
            if fault == "empty":
                return ids, scores[:, :0]
            if fault == "truncated":
                return ids, scores[:, :-1]
            bad = {"negative": -1, "outside": 512, "wrong_max": 0}
            return [bad[fault]] * len(ids), scores

    with pytest.raises(ValueError, match="invalid result"):
        check(Broken(), [8])


@pytest.mark.parametrize("size", [-1, 0])
def test_invalid_vocabulary_before_decode(size):
    engine = Recorder()
    engine.lib.tr_vocab.return_value = size
    with pytest.raises(ValueError, match="invalid vocabulary size"):
        check(engine, [8])
    assert not engine.calls


def test_zero_wins_single_logit_and_handle_is_pointer_sized():
    class Single(Recorder):
        def batch_step_with_logits(self, tokens, slots, positions, *, tokenwise):
            return [0] * len(tokens), np.zeros((len(tokens), 1), dtype=np.float32)

    engine = Single()
    engine.lib.tr_vocab.return_value = 1
    check(engine, [8])
    assert engine.lib.tr_vocab.argtypes == [ctypes.c_void_p]
    engine.lib.tr_vocab.assert_called_once_with(engine.h)


@pytest.mark.parametrize("fault", ["bad_id", "negative_infinity"])
def test_last_row_invalid_in_full_batch(fault):
    class Broken(Recorder):
        def batch_step_with_logits(self, *args, **kwargs):
            ids, scores = super().batch_step_with_logits(*args, **kwargs)
            if len(ids) == 8:
                if fault == "bad_id":
                    ids[-1] = 0
                else:
                    scores[-1, -1] = -np.inf
            return ids, scores

    with pytest.raises(ValueError, match="invalid result"):
        check(Broken(), [8])


def test_partial_width_staggers_last_slot():
    engine = Recorder()
    check(engine, [4])
    assert (True, (0, 1, 2, 3), (7, 6, 5, 4), (73, 74, 75, 19)) in engine.calls

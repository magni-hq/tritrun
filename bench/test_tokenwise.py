"""Exercise the mixed decode checker without a GPU."""
import numpy as np
import pytest

from bench.tokenwise import check


class Recorder:
    def __init__(self, fault=None):
        self.history = {}
        self.calls = []
        self.fault = fault

    def batch_step_with_logits(self, tokens, slots, positions, *, tokenwise):
        self.calls.append((tokenwise, slots, positions))
        rows = []
        for token, slot, pos in zip(tokens, slots, positions, strict=True):
            if pos == 0:
                self.history[slot] = []
            history = self.history[slot]
            assert len(history) == pos
            history.append(token)
            rows.append([token, slot, sum(history)])
        ids = list(tokens)
        logits = np.array(rows, dtype=np.float32)
        if tokenwise and len(tokens) == 120 and positions[0] == 9:
            if self.fault == "bits":
                logits[0, 0] = np.nextafter(logits[0, 0], np.float32(0))
            if self.fault == "id":
                ids[-1] += 1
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
        for repeat in ([2, 7, 8] if width == 8 else [2, 8, 9, width - 1, width]):
            n = width - repeat
            slots = tuple(range(n)) + (n,) * repeat
            positions = (0,) * n + tuple(range(repeat))
            follow = tuple(range(n, -1, -1))
            after = (repeat,) + (1,) * n
            for s, p in zip(slots + follow, positions + after, strict=True):
                assert next(calls) == (False, (s,), (p,))
            assert next(calls) == (True, slots, positions)
            assert next(calls) == (True, follow, after)
    assert not list(calls)


@pytest.mark.parametrize("fault,row", [("bits", 128), ("id", 247)])
def test_followup_drift(fault, row):
    with pytest.raises(AssertionError, match=f"width=128 repeat=9 row={row} "):
        check(Recorder(fault), [128])


def test_reject_nonfinite_followup():
    with pytest.raises(ValueError, match="invalid result"):
        check(Recorder("nan"), [128])

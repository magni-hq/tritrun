"""Sparse continuation with identical greedy tokens across slots."""
from unittest.mock import Mock

import pytest

from bench import decode_grid as grid
from bench.test_decode_contract import SameID


class Pause(SameID):
    def __init__(self, users, fault=None):
        super().__init__()
        self.users = users
        self.fault = fault
        self.calls = []

    def batch_step_with_logits(self, tokens, slots, positions):
        ids, scores = super().batch_step_with_logits(tokens, slots, positions)
        self.calls.append((slots.copy(), positions.copy()))
        if max(slots) >= len(slots):
            # Simulate an inactive slot overwritten by a compact row index.
            if self.fault == "paused" and self.users - 1 in slots:
                self.state[self.users - 2][0] += 1
            if self.fault == "advanced" and self.users - 1 not in slots:
                self.state[self.users - 1][0] += 1
            if self.fault == "dtype":
                scores = scores.astype("float64")
            if self.fault in ("id", "lower"):
                ids[-1] = 8 if self.fault == "id" else 6
        return ids, scores


@pytest.mark.parametrize("users", [8, 9, 32, 63, 64, 127, 128])
def test_resume(users, monkeypatch):
    report = Mock()
    monkeypatch.setattr(grid, "print", report, raising=False)
    engine = Pause(users)
    grid.check(engine, users, resume_logits=True)
    report.assert_called_with(f"{users} resumed streams match single IDs and logits", flush=True)
    seed, first, second, joined = engine.calls[-4:]
    assert joined[0] == list(range(1, users)) + [0]
    assert [engine.state[s][0] for s in range(users)] == list(range(102, 101 + users)) + [101]
    assert seed[1] == [0] * users
    assert sorted(seed[0]) == sorted(joined[0]) == list(range(users))
    assert first[0] == list(range(users - 1, -1, -2))
    assert second[0] == list(range(users - 2, -1, -2))
    assert first[1] + second[1] == [1] * users
    assert joined[1] == [2] * users


@pytest.mark.parametrize("fault, message", [
    ("paused", "resume logits at slot 126, position 1"),
    ("advanced", "resume logits at slot 127, position 2"),
    ("id", "resume ID mismatch"),
    ("lower", "resume ID mismatch"),
    ("dtype", "64 x 1024 float32"),
])
def test_resume_fault(fault, message):
    with pytest.raises(AssertionError, match=message):
        grid.check(Pause(128, fault), 128, resume_logits=True)

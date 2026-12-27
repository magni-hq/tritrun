"""CPU fixtures for the decode grid oracle."""
from types import SimpleNamespace

import numpy as np
import pytest

from bench.decode_grid import check


class Recorder:
    h = None
    lib = SimpleNamespace(tr_vocab=lambda _: 1024)

    def __init__(self, fault=None):
        self.fault = fault
        self.state = {}
        self.widths = set()

    def generate(self, prompt, steps, drafts, eos):
        assert drafts == 0 and eos == [-1]
        count = steps - (self.fault == "short")
        return [prompt[0] + i + 1 for i in range(count)], {}

    def batch_step_logits(self, tokens, slots, positions, *, tokenwise=False):
        if tokenwise and self.fault == "disabled":
            raise RuntimeError("exact grid disabled")
        _, scores = self.advance(tokens, slots, positions)
        if self.fault == "drop" and len(tokens) == 8:
            return scores[:-1]
        return scores

    def advance(self, tokens, slots, positions):
        scores = np.zeros((len(tokens), 1024), dtype=np.float32)
        for row, (token, slot, pos) in enumerate(zip(tokens, slots, positions)):
            if pos == 0:
                self.state[slot] = []
            assert len(self.state[slot]) == pos
            self.state[slot].append(token)
            scores[row, :pos+1] = self.state[slot]
        return [t + 1 for t in tokens], scores

    def batch_step_with_logits(self, tokens, slots, positions):
        self.widths.add(len(slots))
        ids, scores = self.advance(tokens, slots, positions)
        if len(slots) == 33 and positions[0] == 2:
            if self.fault == "swap":
                scores[[0, 32]] = scores[[32, 0]]
            if self.fault == "id":
                ids[-1] += 1
            if self.fault == "stale":
                scores[-1, 0] -= 1
            if self.fault == "nonfinite":
                scores[0, 0] = np.nan
            if self.fault == "columns":
                scores = scores[:, :-1]
        return ids, scores


@pytest.mark.parametrize("users", [8, 32, 33, 64, 128])
def test_widths(users):
    engine = Recorder()
    check(engine, users)
    assert engine.widths == {k for k in (1, 7, 8, 9, 16, 31, 32, 33, 64, 127, 128) if k <= users}
    assert max(engine.state) == users - 1


@pytest.mark.parametrize("fault", ["drop", "short", "swap", "id", "stale", "nonfinite", "columns"])
def test_reject_bad_output(fault):
    with pytest.raises(AssertionError):
        check(Recorder(fault), 33)


def test_disabled_native_grid():
    with pytest.raises(RuntimeError, match="exact grid disabled"):
        check(Recorder("disabled"), 8)


class ServingRecorder(Recorder):
    def __init__(self, fault=None):
        super().__init__(fault)
        self.calls = []

    def batch_step(self, tokens, slots, positions):
        width = len(slots)
        pos = positions[0]
        assert positions == [pos] * width
        if pos == 0:
            assert len(set(tokens)) == width
            assert all(t != self.state[s][0] for t, s in zip(tokens, slots))
        else:
            assert tokens == [self.state[s][0] + pos for s in slots]
        assert sorted(slots) == list(range(width))
        assert slots[0] == (width - 1 - pos) % width
        self.calls.append((width, pos))
        ids, _ = self.advance(tokens, slots, positions)
        if width == 65 and pos == 2:
            if self.fault == "truncate":
                return ids[:-1]
            if self.fault == "permute":
                ids[0], ids[-1] = ids[-1], ids[0]
        return ids


@pytest.mark.parametrize("users", [8, 17, 128])
def test_all_serving_widths(users):
    engine = ServingRecorder()
    check(engine, users, all_ids=True)
    assert engine.calls == [(w, pos) for w in range(users, 7, -1) for pos in range(3)]


@pytest.mark.parametrize("fault", ["truncate", "permute"])
def test_serving_fault_between_tile_boundaries(fault):
    engine = ServingRecorder(fault)
    with pytest.raises(AssertionError, match="ID-only mismatch at width 65, position 2"):
        check(engine, 66, all_ids=True)


def test_prompt_ownership_across_widths():
    class Owners(ServingRecorder):
        def batch_step(self, tokens, slots, positions):
            if positions[0] == 0:
                # Rotate the preceding full owner list one place to the right.
                self.prompts = self.prompts[-1:] + self.prompts[:-1]
                assert tokens == [self.prompts[s] for s in slots]
            return super().batch_step(tokens, slots, positions)

    engine = Owners()
    engine.prompts = list(range(101, 118))
    check(engine, 17, all_ids=True)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("row", [0, 63, 64])
def test_previous_width_output_row(position, row):
    class StaleRow(ServingRecorder):
        def batch_step(self, tokens, slots, positions):
            ids = super().batch_step(tokens, slots, positions)
            if positions[0] == position:
                if len(ids) == 66:
                    self.previous = ids[row]
                elif len(ids) == 65:
                    ids[row] = self.previous
            return ids

    with pytest.raises(AssertionError, match=f"ID-only mismatch at width 65, position {position}"):
        check(StaleRow(), 66, all_ids=True)


def test_no_empty_serving_sweep():
    with pytest.raises(ValueError, match="at least 8"):
        check(Recorder(), 7, all_ids=True)

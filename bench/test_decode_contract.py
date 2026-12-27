"""CPU checks for decode grid boundaries and single-run references."""
from types import SimpleNamespace

import numpy as np
import pytest

from bench import decode_grid as grid
from bench.test_decode_grid import Recorder


@pytest.mark.parametrize("args,users,all_ids", [
    ([], 128, False),
    (["--users", "1"], 1, False),
    (["--users", "8", "--all-ids"], 8, True),
])
def test_cli_dispatch(monkeypatch, args, users, all_ids):
    calls = []
    engine = SimpleNamespace(batch_init=calls.append)
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.setenv("TR_BATCH_WIDE", "0")
    monkeypatch.setattr(grid, "Engine", lambda *a, **kw: engine)

    def record(instance, width, **options):
        calls.append((instance, width, options.get("all_ids", False)))

    monkeypatch.setattr(grid, "check", record)
    grid.main(["model", *args])
    assert calls == [users, (engine, users, all_ids)]


@pytest.mark.parametrize("args,exact,wide", [
    (["--users", "0"], "1", "0"),
    (["--users", "129"], "1", "0"),
    (["--users", "7", "--all-ids"], "1", "0"),
    ([], "0", "0"),
    ([], "2", "0"),
    ([], "1", "1"),
])
def test_cli_rejects_before_load(monkeypatch, args, exact, wide):
    monkeypatch.setenv("TR_BATCH_EXACT", exact)
    monkeypatch.setenv("TR_BATCH_WIDE", wide)
    monkeypatch.setattr(grid, "Engine", lambda *a, **kw: pytest.fail("unexpected load"))
    with pytest.raises(SystemExit) as exc:
        grid.main(["model", *args])
    assert exc.value.code == 2


@pytest.mark.parametrize("users,all_ids", [(0, False), (129, False), (7, True)])
def test_invalid_capacity(users, all_ids):
    with pytest.raises(ValueError, match="users"):
        grid.check(None, users, all_ids=all_ids)


@pytest.mark.parametrize("shape,dtype", [
    ((1, 3), np.float32), ((3, 3), np.float32),
    ((2, 2), np.float32), ((2, 4), np.float32),
    ((2, 3), np.float16), ((2, 3), np.float64),
])
def test_logit_layout(shape, dtype):
    with pytest.raises(AssertionError, match="float32 logits"):
        grid.validate(np.zeros(shape, dtype=dtype), 2, 3)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_nonfinite_score(bad):
    scores = np.zeros((2, 3), dtype=np.float32)
    scores[-1, -1] = bad
    with pytest.raises(AssertionError, match="nonfinite"):
        grid.validate(scores, 2, 3)


def test_probe_vocabulary():
    class Small(Recorder):
        def advance(self, tokens, slots, positions):
            ids, scores = super().advance(tokens, slots, positions)
            return ids, scores[:, :self.lib.tr_vocab(self.h)]

    engine = Small()
    engine.lib = SimpleNamespace(tr_vocab=lambda _: 972)
    with pytest.raises(ValueError, match="vocabulary"):
        grid.check(engine, 1)
    engine.lib = SimpleNamespace(tr_vocab=lambda _: 973)
    grid.check(engine, 1)


def test_reference_sequence():
    calls = []

    class Trace(Recorder):
        def generate(self, prompt, steps, drafts, eos):
            calls.append(("generate", prompt, steps))
            return super().generate(prompt, steps, drafts, eos)

        def batch_step_logits(self, tokens, slots, positions, *, tokenwise=False):
            calls.append((tokens, slots, positions, tokenwise))
            return super().batch_step_logits(tokens, slots, positions, tokenwise=tokenwise)

    grid.check(Trace())
    expected = [([101], [0], [0], True)]
    for width in (1, 7, 8, 9, 16, 31, 32, 33, 64, 127, 128):
        for pos, token in enumerate((101, 239, 972)):
            expected.append(([token] * width, list(range(width))[::-1], [pos] * width, False))
    for prompt in range(101, 229):
        expected.append(("generate", [prompt], 3))
        for pos in range(3):
            expected.append(([prompt + pos], [0], [pos], False))
    assert calls == expected


@pytest.mark.parametrize("serving", [False, True])
@pytest.mark.parametrize("delta", [-1, 1])
def test_wrong_greedy_id(serving, delta):
    class WrongID(Recorder):
        def batch_step_with_logits(self, tokens, slots, positions):
            ids, scores = self.advance(tokens, slots, positions)
            if not serving:
                ids[0] += delta
            return ids, scores

        def batch_step(self, tokens, slots, positions):
            ids, _ = self.advance(tokens, slots, positions)
            ids[0] += delta
            return ids

    with pytest.raises(AssertionError, match="ID-only mismatch" if serving else "greedy mismatch"):
        grid.check(WrongID(), 8, all_ids=serving)

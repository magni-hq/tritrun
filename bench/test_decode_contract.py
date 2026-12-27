"""CPU checks of inputs and failures in the decode parity benchmark."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from bench import decode_grid as grid
from bench.test_decode_grid import Recorder


@pytest.mark.parametrize("shape,dtype", [
    ((7, 973), "f4"), ((9, 973), "f4"), ((8, 974), "f4"),
    ((8, 973), "f2"), ((8, 973), "f8"), ((8, 973), "i4"),
])
def test_invalid_matrix(shape, dtype):
    with pytest.raises(AssertionError, match="8 x 973 float32"):
        grid.validate(np.zeros(shape, dtype=dtype), 8, 973)


@pytest.mark.parametrize("users,flags", [
    (0, {}), (129, {}), (7, {"all_ids": True}), (7, {"mixed_ids": True}),
    (8, {"all_ids": True, "mixed_ids": True}),
])
def test_invalid_sweep(users, flags):
    with pytest.raises(ValueError, match="users"):
        grid.check(None, users, **flags)


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.delenv("TR_BATCH_WIDE", raising=False)
    load = Mock()
    monkeypatch.setattr(grid, "Engine", load)
    return load


@pytest.mark.parametrize("args", [
    ["--users", "0"], ["--users", "129"], ["--users", "7", "--all-ids"],
    ["--users", "7", "--mixed-ids"], ["--all-ids", "--mixed-ids"],
])
def test_invalid_cli(loader, args):
    with pytest.raises(SystemExit) as err:
        grid.main(["model", *args])
    assert err.value.code == 2
    loader.assert_not_called()


@pytest.mark.parametrize("exact", ["0", "01", "1suffix", ""])
def test_exact_required(loader, monkeypatch, exact):
    monkeypatch.setenv("TR_BATCH_EXACT", exact)
    with pytest.raises(SystemExit) as err:
        grid.main(["model"])
    assert err.value.code == 2
    loader.assert_not_called()


@pytest.mark.parametrize("args,users,all_ids,mixed_ids", [
    ([], 128, False, False), (["--users", "1"], 1, False, False),
    (["--users", "8", "--all-ids"], 8, True, False),
    (["--users", "8", "--mixed-ids"], 8, False, True),
])
def test_cli_dispatch(loader, monkeypatch, args, users, all_ids, mixed_ids):
    check = Mock()
    monkeypatch.setattr(grid, "check", check)
    grid.main(["model", *args])
    loader.assert_called_once_with("model", ctx=1536, mtp=False)
    loader.return_value.batch_init.assert_called_once_with(users)
    check.assert_called_once_with(loader.return_value, users, all_ids=all_ids, mixed_ids=mixed_ids)


def test_probe_and_single_runs():
    class MinimumVocab(Recorder):
        lib = SimpleNamespace(tr_vocab=lambda _: 973)

        def advance(self, *args):
            ids, scores = super().advance(*args)
            return ids, scores[:, :973]

    engine = MinimumVocab()
    engine.batch_step_logits = Mock(wraps=engine.batch_step_logits)
    engine.generate = Mock(wraps=engine.generate)
    grid.check(engine, 8)
    calls = [call([101], [0], [0], tokenwise=True)]
    for width in (1, 7, 8):
        for pos, token in enumerate([101, 239, 972]):
            calls.append(call([token] * width, list(range(width))[::-1], [pos] * width))
    for prompt in range(101, 109):
        for pos in range(3):
            calls.append(call([prompt + pos], [0], [pos]))
    assert engine.batch_step_logits.call_args_list == calls
    assert engine.generate.call_args_list == [call([p], 3, 0, [-1]) for p in range(101, 109)]


def test_small_vocab():
    engine = Recorder()
    engine.lib = SimpleNamespace(tr_vocab=lambda _: 972)
    with pytest.raises(ValueError, match="vocabulary too small"):
        grid.check(engine, 1)


def test_extra_single_id():
    engine = Recorder()
    engine.generate = lambda *a: ([102, 103, 104, 105], {})
    with pytest.raises(AssertionError, match="single run"):
        grid.check(engine, 1)


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("mode,reason", [
    (None, "greedy mismatch"), ("mixed_ids", "mixed ID mismatch"), ("all_ids", "ID-only mismatch"),
])
def test_wrong_id(mode, reason, delta):
    class Corrupt(Recorder):
        def batch_step_with_logits(self, *args):
            ids, scores = super().batch_step_with_logits(*args)
            if mode is None:
                ids[-1] += delta
            return ids, scores

        def batch_step(self, *args):
            ids, _ = self.advance(*args)
            ids[-1] += delta
            return ids

    with pytest.raises(AssertionError, match=reason):
        grid.check(Corrupt(), 8, **({mode: True} if mode else {}))

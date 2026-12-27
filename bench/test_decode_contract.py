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
    check.assert_called_once_with(loader.return_value, users, all_ids=all_ids, mixed_ids=mixed_ids,
                                  mixed_logits=False, resume_logits=False)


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


@pytest.mark.parametrize("phase", ["probe", "shared", "single", "batched"])
def test_nonfinite_at_each_stage(phase):
    class Broken(Recorder):
        generating = False

        def generate(self, *args):
            self.generating = True
            return super().generate(*args)

        def batch_step_logits(self, *args, tokenwise=False):
            scores = super().batch_step_logits(*args, tokenwise=tokenwise)
            stage = "probe" if tokenwise else "single" if self.generating else "shared"
            if stage == phase:
                scores[-1, -1] = np.inf
            return scores

        def batch_step_with_logits(self, *args):
            ids, scores = super().batch_step_with_logits(*args)
            if phase == "batched":
                scores[-1, -1] = np.inf
            return ids, scores

    with pytest.raises(AssertionError, match="nonfinite logits"):
        grid.check(Broken(), 8)


def test_mixed_reset_order():
    # A stride larger than the user count keeps different positions distinct.
    # Values encode the original prompt in the low byte, position in the high.
    class Trace(Recorder):
        def generate(self, prompt, steps, drafts, eos):
            return [prompt[0] + 256 * i for i in range(1, steps + 1)], {}

        def advance(self, tokens, slots, positions):
            _, scores = super().advance(tokens, slots, positions)
            return [token + 256 for token in tokens], scores

        def batch_step(self, tokens, slots, positions):
            assert len(set(tokens)) == len(slots)
            assert [t // 256 for t in tokens] == positions
            calls.append((slots, [t % 256 for t in tokens]))
            return self.advance(tokens, slots, positions)[0]

    calls = []
    grid.check(Trace(), 9, mixed_ids=True)
    # Nine slots exercise each restart group once and then retire slot eight.
    assert calls == [
        (list(range(9)), [102, 103, 104, 105, 106, 107, 108, 109, 101]),
        ([3, 4, 5, 6, 7, 8, 0, 1, 2], [105, 109, 107, 108, 103, 101, 102, 106, 104]),
        (list(range(9)), [102, 106, 107, 105, 109, 101, 108, 103, 104]),
        ([3, 4, 5, 6, 7, 2, 0, 1], [108, 109, 101, 102, 103, 107, 105, 106]),
    ]


def test_default_width_and_logit_rotation():
    class Rotation(Recorder):
        def batch_step_with_logits(self, tokens, slots, positions):
            width = len(slots)
            pos = positions[0]
            assert slots == [(width - 1 + pos - r) % width for r in range(width)]
            if width == 8 and pos == 0:
                assert tokens == list(range(228, 220, -1))
            return super().batch_step_with_logits(tokens, slots, positions)

    engine = Rotation()
    grid.check(engine)
    assert max(engine.widths) == 128


@pytest.mark.parametrize("mode,final", [("mixed_ids", "mixed ID"), ("all_ids", "ID-only")])
def test_progress_flushed(monkeypatch, mode, final):
    from bench.test_decode_grid import ServingRecorder

    output = Mock()
    monkeypatch.setattr(grid, "print", output, raising=False)
    engine = ServingRecorder()
    if mode == "mixed_ids":
        engine.batch_step = lambda *a: engine.advance(*a)[0]
    grid.check(engine, 8, **{mode: True})
    assert output.call_args_list == [
        *(call(f"{w} rows match one-row logits", flush=True) for w in (1, 7, 8)),
        *(call(f"{w} distinct streams match single IDs and one-row logits", flush=True)
          for w in (1, 7, 8)),
        call(f"{final} widths 8..8 match single runs", flush=True),
    ]


def test_script_entrypoint(monkeypatch, capsys):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", [grid.__file__, "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(grid.__file__, run_name="__main__")
    assert exc.value.code == 0
    assert "--mixed-ids" in capsys.readouterr().out


class SameID(Recorder):
    """Return a constant greedy ID but retain the history in lower scores."""

    def generate(self, prompt, steps, drafts, eos):
        return [7] * steps, {}

    def advance(self, tokens, slots, positions):
        _, scores = super().advance(tokens, slots, positions)
        scores[:, 7] = 1024
        return [7] * len(tokens), scores

    def batch_step_with_logits(self, tokens, slots, positions):
        ids, scores = self.advance(tokens, slots, positions)
        if len(set(positions)) == 3:
            self.widths.add(len(slots))
            if self.fault == "swap":
                scores[[0, -1]] = scores[[-1, 0]]
            if self.fault == "last row":
                scores[-1, -1] = 1
            if self.fault == "wrong ID":
                ids[-1] -= 1
            if self.fault == "nonfinite":
                scores[-1, -1] = np.nan
            if self.fault == "truncate":
                scores = scores[:-1]
        return ids, scores


@pytest.mark.parametrize("users", [8, 12, 128])
def test_mixed_logits(users, capsys):
    engine = SameID()
    grid.check(engine, users, mixed_logits=True)
    assert engine.widths == set(range(8, users + 1))
    assert f"mixed ID and logit widths 8..{users} match single runs" in capsys.readouterr().out


@pytest.mark.parametrize("fault,message", [
    ("swap", "mixed logits at width 8, tick 2, slot 0, position 2"),
    ("last row", "mixed logits at width 8, tick 2, slot 7, position 1"),
    ("wrong ID", "mixed ID mismatch at width 8, tick 2"),
    ("nonfinite", "nonfinite logits"), ("truncate", "8 x 1024 float32"),
])
def test_mixed_logit_faults(fault, message):
    with pytest.raises(AssertionError, match=message):
        grid.check(SameID(fault), 8, mixed_logits=True)


def test_mixed_logits_cli(loader, monkeypatch):
    check = Mock()
    monkeypatch.setattr(grid, "check", check)
    for other in (["--users", "7"], ["--mixed-ids"], ["--all-ids"]):
        with pytest.raises(SystemExit) as err:
            grid.main(["model", "--mixed-logits", *other])
        assert err.value.code == 2
    loader.assert_not_called()
    grid.main(["model", "--mixed-logits", "--users", "8"])
    check.assert_called_once_with(loader.return_value, 8, all_ids=False, mixed_ids=False,
                                  mixed_logits=True, resume_logits=False)


def test_resume_logits_cli(loader, monkeypatch):
    check = Mock()
    monkeypatch.setattr(grid, "check", check)
    for other in (["--users", "7"], ["--mixed-ids"], ["--mixed-logits"], ["--all-ids"]):
        with pytest.raises(SystemExit) as err:
            grid.main(["model", "--resume-logits", *other])
        assert err.value.code == 2
    loader.assert_not_called()
    grid.main(["model", "--resume-logits", "--users", "8"])
    check.assert_called_once_with(loader.return_value, 8, all_ids=False, mixed_ids=False,
                                  mixed_logits=False, resume_logits=True)

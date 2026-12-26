import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tritrun.engine import Engine


@pytest.mark.parametrize("width,row", [(1, 0), (8, 0), (8, 3), (17, 8), (128, 127)])
@pytest.mark.parametrize("legacy", [False, True])
def test_logit_row(width, row, legacy, monkeypatch):
    engine = Engine.__new__(Engine)
    engine.h = 7
    calls = []

    def step(h, n, tokens, slots, positions, ids, ptr, *selected):
        assert h == 7 and n == width
        assert selected == (() if legacy else (row,))
        assert tokens[:n] == list(range(n)) and positions[:n] == [0]*n
        assert slots[:n] == list(reversed(range(n)))
        calls.append(n)
        for i in range(n):
            ids[i] = n-i
            if legacy or i == row:
                for j in range(3):
                    ptr[3*(i if legacy else 0)+j] = 100*i+j
        return 0

    lib = SimpleNamespace(tr_batch_prefill=Mock(), tr_batch_init=Mock(return_value=0), tr_vocab=Mock(return_value=3),
                          tr_batch_step=Mock(side_effect=step))
    if not legacy:
        lib.tr_batch_step_row = Mock(side_effect=step)
    engine.lib = lib
    engine.batch_init(width)
    args = (list(range(width)), list(reversed(range(width))), [0]*width)
    for bad in (-1, width, 2**32):
        with pytest.raises(ValueError):
            engine.batch_step_with_logit_row(*args, bad)
    with pytest.raises(TypeError):
        engine.batch_step_with_logit_row(*args, 0.5)
    assert not calls
    with monkeypatch.context() as m:
        alloc = Mock(wraps=np.empty)
        m.setattr(np, "empty", alloc)
        ids, scores = engine.batch_step_with_logit_row(*args, np.int64(row))
        alloc.assert_called_once_with((width if legacy else 1, 3), dtype=np.float32)
    assert calls == [width] and ids == list(range(width, 0, -1))
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, 100*row + np.arange(3))
    if not legacy:
        assert lib.tr_batch_step_row.argtypes == lib.tr_batch_step.argtypes + [ctypes.c_int]
        lib.tr_batch_step.assert_not_called()
        lib.tr_batch_step_row.side_effect = None
        lib.tr_batch_step_row.return_value = -1
        with pytest.raises(ValueError):
            engine.batch_step_with_logit_row(*args, row)


def test_batch_step_default_still_returns_only_scores():
    engine = Engine.__new__(Engine)
    engine.h = 7
    engine.capacity = 2
    engine.lib = SimpleNamespace(tr_vocab=Mock(return_value=3), tr_batch_step=Mock(return_value=0))
    rows = engine._batch_step([0, 1], [0, 1], [0, 0], True)
    assert rows.shape == (2, 3)


@pytest.mark.parametrize("legacy", [False, True])
def test_tokenwise_logit_row(legacy, monkeypatch):
    engine = Engine.__new__(Engine)
    engine.h = 7
    engine.capacity = 2
    lib = engine.lib = SimpleNamespace(tr_batch_step=Mock(argtypes=[]), tr_batch_step_row=Mock(),
                                       tr_vocab=Mock(return_value=3))

    def advance(handle, n, tokens, slots, positions, ids, ptr, *selected):
        assert (handle, n, tokens[:], slots[:], positions[:]) == (7, 3, [1, 0, 2], [1, 1, 0], [0, 1, 0])
        assert selected == (() if legacy else (1,))
        ids[:] = [2, 1, 0]
        for i in range(9 if legacy else 3):
            ptr[i] = i if legacy else i + 3
        return 0

    args = ([1, 0, 2], [1, 1, 0], [0, 1, 0], 1)
    with pytest.raises(RuntimeError, match="rebuild"):
        engine.batch_step_with_logit_row(*args, tokenwise=True)
    full = lib.tr_batch_step_tokenwise = Mock(side_effect=advance)
    if not legacy:
        lib.tr_batch_step_tokenwise_row = Mock(side_effect=advance)
    step = full if legacy else lib.tr_batch_step_tokenwise_row
    with monkeypatch.context() as m:
        alloc = Mock(wraps=np.empty)
        m.setattr(np, "empty", alloc)
        ids, scores = engine.batch_step_with_logit_row(*args, tokenwise=True)
        alloc.assert_called_once_with((3 if legacy else 1, 3), dtype=np.float32)
    assert ids == [2, 1, 0]
    np.testing.assert_array_equal(scores, [3, 4, 5])
    assert step.argtypes == ([] if legacy else [ctypes.c_int])
    step.side_effect = [-2, -1]
    with pytest.raises(RuntimeError, match="TR_BATCH_EXACT"):
        engine.batch_step_with_logit_row(*args, tokenwise=True)
    with pytest.raises(ValueError, match="invalid batch"):
        engine.batch_step_with_logit_row(*args, tokenwise=True)
    assert step.call_count == 3
    if not legacy:
        full.assert_not_called()
    lib.tr_batch_step.assert_not_called()
    lib.tr_batch_step_row.assert_not_called()


def test_tokenwise_row_without_ordinary_row_symbol():
    engine = Engine.__new__(Engine)
    engine.h = 7
    engine.capacity = 1

    def advance(handle, n, tokens, slots, positions, ids, ptr, row):
        assert n == 1 and row == 0
        ids[0] = 1
        ptr[0], ptr[1] = 0.0, 1.0
        return 0

    engine.lib = SimpleNamespace(tr_batch_step=Mock(argtypes=[]), tr_vocab=Mock(return_value=2),
                                 tr_batch_step_tokenwise_row=Mock(side_effect=advance))
    ids, scores = engine.batch_step_with_logit_row([0], [0], [0], 0, tokenwise=True)
    assert ids == [1] and scores.tolist() == [0.0, 1.0]
    engine.lib.tr_batch_step.assert_not_called()

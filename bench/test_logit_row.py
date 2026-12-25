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


def test_tokenwise_rejects_single_row_before_dispatch():
    engine = Engine.__new__(Engine)
    engine.capacity = 2
    engine.lib = SimpleNamespace(tr_batch_step=Mock(), tr_batch_step_row=Mock())
    with pytest.raises(ValueError, match="ordinary step"):
        engine._batch_step([1], [0], [0], True, tokenwise=True, row=0)
    engine.lib.tr_batch_step_row.assert_not_called()

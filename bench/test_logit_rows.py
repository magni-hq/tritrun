import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tritrun.engine import Engine


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("selected", [[0], [1, 7], [0, 7, 8, 127], list(range(128))])
def test_compact_logits(legacy, selected, monkeypatch):
    width = 128
    args = list(range(width)), list(reversed(range(width))), [0] * width
    engine = Engine.__new__(Engine)
    engine.h = 17

    def step(h, n, tokens, slots, positions, ids, ptr, *extra):
        assert h == 17 and n == width
        assert (tokens[:n], slots[:n], positions[:n]) == args
        if legacy:
            assert not extra
            rows = range(n)
        else:
            count, indices = extra
            assert count == len(selected)
            assert indices[:count] == selected
            rows = selected
        for i in range(n):
            ids[i] = i % 3
        for j, i in enumerate(rows):
            for k in range(3):
                ptr[3*j+k] = 100*i+k
        return 0

    lib = SimpleNamespace(tr_batch_init=Mock(return_value=0), tr_batch_prefill=Mock(),
                          tr_batch_step=Mock(side_effect=step), tr_vocab=Mock(return_value=3))
    if not legacy:
        lib.tr_batch_step_rows = Mock(side_effect=step)
    engine.lib = lib
    engine.batch_init(width)
    run = engine.batch_step_with_logit_rows
    for bad in ([], [-1], [-1, 1], [128], [0, 128], [2, 2], [4, 2], range(129), [0, 2**32]):
        with pytest.raises(ValueError):
            run(*args, bad)
    with pytest.raises(TypeError):
        run(*args, [1, 1.5])
    with monkeypatch.context() as m:
        alloc = Mock(wraps=np.empty)
        m.setattr(np, "empty", alloc)
        ids, scores = run(*args, iter(np.array(selected)))
        alloc.assert_called_once_with((width if legacy else len(selected), 3), dtype=np.float32)
    assert ids == [i % 3 for i in range(width)]
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, np.array(selected)[:, None]*100 + np.arange(3))
    if legacy:
        lib.tr_batch_step.assert_called_once()
        return
    lib.tr_batch_step.assert_not_called()
    lib.tr_batch_step_rows.assert_called_once()
    assert lib.tr_batch_step_rows.argtypes == lib.tr_batch_step.argtypes + [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.tr_batch_step_rows.side_effect = None
    lib.tr_batch_step_rows.return_value = -1
    with pytest.raises(ValueError):
        run(*args, selected)
    lib.tr_batch_step.assert_not_called()


def test_reject_oversized_iterator_before_step():
    engine = Engine.__new__(Engine)
    rows = iter(range(130))
    with pytest.raises(ValueError, match="distinct increasing"):
        engine.batch_step_with_logit_rows(range(129), range(129), [0]*129, rows)
    assert next(rows) == 129


def test_first_row_still_uses_single_output():
    engine = Engine.__new__(Engine)
    engine.h = 1
    engine.capacity = 2
    lib = SimpleNamespace(tr_vocab=Mock(return_value=3), tr_batch_step=Mock(argtypes=[]),
                          tr_batch_step_row=Mock(return_value=0))
    engine.lib = lib
    ids, scores = engine.batch_step_with_logit_row([1, 2], [1, 0], [0, 0], 0)
    assert ids == [0, 0]
    assert scores.base.shape == (1, 3)
    lib.tr_batch_step_row.assert_called_once()
    lib.tr_batch_step.assert_not_called()
    lib.tr_batch_step.return_value = 0
    full = engine.batch_step_logits([1, 2], [1, 0], [0, 0])
    assert full.shape == (2, 3)
    lib.tr_batch_step.assert_called_once()

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tritrun.engine import Engine


def binding(step):
    engine = Engine.__new__(Engine)
    engine.h = 1
    engine.capacity = 128
    engine.lib = SimpleNamespace(tr_vocab=Mock(return_value=3), tr_batch_step=step)
    return engine


@pytest.mark.parametrize("n", [1, 8, 32, 64, 128])
def test_dual_result_advances_once(n):
    calls = []

    def step(handle, width, tokens, slots, positions, out, ptr):
        calls.append(ptr is not None)
        for i in range(width):
            out[i] = i % 3
            if ptr is not None:
                for j in range(3):
                    ptr[3*i+j] = float(j == out[i])
        return 0

    engine = binding(step)
    args = ([1]*n, list(range(n)), [0]*n)
    ids, scores = engine.batch_step_with_logits(*args)
    assert calls == [True]
    assert ids == [i % 3 for i in range(n)] == engine.batch_step(*args)
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, np.eye(3)[ids])
    np.testing.assert_array_equal(scores, engine.batch_step_logits(*args))
    assert calls == [True, False, True]


def test_invalid_rows():
    step = Mock(return_value=1)
    engine = binding(step)
    with pytest.raises(ValueError, match="aligned"):
        engine.batch_step_with_logits([0], [], [0])
    step.assert_not_called()
    with pytest.raises(ValueError, match="invalid batch"):
        engine.batch_step_with_logits([0], [0], [0])
    step.assert_called_once()

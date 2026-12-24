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


def test_slot_end_tokens():
    engine = binding(None)
    update = engine.lib.tr_batch_set_eog = Mock(return_value=0)
    engine.batch_set_eog(127, iter([0, 2]))
    handle, slot, tokens, count = update.call_args.args
    assert (handle, slot, list(tokens), count) == (1, 127, [0, 2], 2)
    engine.batch_set_eog(127, ())
    assert update.call_args.args[-1] == 0
    for slot, ids in [(-1, []), (128, []), (2**32, []), (0, [1, 1]),
                      (0, range(9)), (0, [-1]), (0, [2**32])]:
        with pytest.raises(ValueError):
            engine.batch_set_eog(slot, ids)
    assert update.call_count == 2
    update.return_value = -1
    with pytest.raises(ValueError, match="vocabulary"):
        engine.batch_set_eog(1, [3])


def test_mask_boundaries_and_abi():
    import ctypes
    engine = binding(None)
    update = engine.lib.tr_batch_set_eog = Mock(return_value=0)
    with pytest.raises(TypeError):
        engine.batch_set_eog(0.0, ())
    remaining = iter(range(10))
    with pytest.raises(ValueError, match="eight"):
        engine.batch_set_eog(0, remaining)
    assert next(remaining) == 9
    update.assert_not_called()
    engine.batch_set_eog(0, range(8))
    assert update.argtypes == [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    handle, slot, tokens, count = update.call_args.args
    assert (handle, slot, list(tokens), count) == (1, 0, list(range(8)), 8)
    del engine.capacity
    with pytest.raises(ValueError, match="initialize"):
        engine.batch_set_eog(0, ())


@pytest.mark.parametrize("method", ["batch_step", "batch_step_logits", "batch_step_with_logits"])
def test_tokenwise_requires_explicit_support(method):
    default = Mock(return_value=0)
    engine = binding(default)
    advance = getattr(engine, method)
    args = ([1, 1, 1], [0, 1, 1], [0, 0, 1])
    with pytest.raises(RuntimeError, match="rebuild"):
        advance(*args, tokenwise=True)
    explicit = engine.lib.tr_batch_step_tokenwise = Mock(side_effect=[-2, -1, 0])
    with pytest.raises(RuntimeError, match="TR_BATCH_EXACT"):
        advance(*args, tokenwise=True)
    with pytest.raises(ValueError, match="invalid batch"):
        advance(*args, tokenwise=True)
    advance(*args, tokenwise=True)
    assert explicit.call_count == 3
    assert explicit.argtypes == default.argtypes
    default.assert_not_called()
    advance(*args)
    default.assert_called_once()


def test_raw_batch_defaults_and_error_codes():
    def record(handle, n, tokens, slots, positions, out, ptr):
        assert (handle, n) == (1, 2)
        assert (list(tokens), list(slots), list(positions)) == ([17, 23], [5, 9], [2, 4])
        assert ptr is not None
        out[:] = [10, 11]
        for i in range(6):
            ptr[i] = i
        return 0

    args = ([17, 23], [5, 9], [2, 4], True)
    default = Mock(side_effect=record)
    engine = binding(default)
    np.testing.assert_array_equal(engine._batch_step(*args), [[0, 1, 2], [3, 4, 5]])
    default.assert_called_once()
    default.side_effect = None
    default.return_value = -2
    with pytest.raises(ValueError, match="invalid batch"):
        engine._batch_step(*args)
    step = engine.lib.tr_batch_step_tokenwise = Mock(side_effect=record)
    ids, scores = engine._batch_step(*args, return_ids=True, tokenwise=True)
    assert ids == [10, 11]
    np.testing.assert_array_equal(scores, [[0, 1, 2], [3, 4, 5]])
    step.side_effect = None
    step.return_value = -3
    with pytest.raises(ValueError, match="invalid batch"):
        engine._batch_step(*args, tokenwise=True)


def test_symbol_presence_does_not_call_bool():
    class Step:
        def __bool__(self):
            raise AssertionError("unexpected truth test")

        def __call__(self, handle, n, tokens, slots, positions, out, ptr):
            out[0] = 81
            return 0

    engine = binding(Mock())
    engine.lib.tr_batch_step_tokenwise = Step()
    assert engine.batch_step([19], [0], [0], tokenwise=True) == [81]

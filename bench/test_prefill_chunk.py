"""CPU checks for prompt chunks crossing the native boundary."""
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tritrun.engine import Engine


@pytest.fixture
def engine():
    e = Engine.__new__(Engine)
    e.capacity, e.ctx = 128, 32768
    e.h = 2**40 + 73
    e.lib = SimpleNamespace(tr_batch_prefill=Mock(return_value=0))
    return e


class Changing(list):
    def __iter__(self):
        if getattr(self, "seen", False):
            return iter([99] * len(self))
        self.seen = True
        return super().__iter__()


@pytest.mark.parametrize("width", [1, 2, 127, 128])
def test_snapshot(engine, width):
    calls = []
    integer = ctypes.c_int
    ptr = ctypes.POINTER(integer)

    @ctypes.CFUNCTYPE(integer, ctypes.c_void_p, integer, ptr, integer, integer, ptr)
    def native(handle, n, tokens, slot, pos, out):
        calls.append((handle, tokens[:n], slot, pos))
        out[0] = 42
        return 0

    engine.lib.tr_batch_prefill = native
    pos = engine.ctx - width
    assert engine.batch_prefill(Changing(range(width)), 127, pos) == 42
    assert calls == [(engine.h, list(range(width)), 127, pos)]


@pytest.mark.parametrize("tokens,slot,pos", [
    ([], 0, 0), (range(129), 0, 0), ([1, 2], 0, 32767),
    ([True], 0, 0), ([1.5], 0, 0), ([-1], 0, 0), ([2**31], 0, 0),
    ([1], True, 0), ([1], 128, 0), ([1], 0, 1.5), ([1], 0, -1),
])
def test_invalid(engine, tokens, slot, pos):
    with pytest.raises(ValueError):
        engine.batch_prefill(tokens, slot, pos)
    engine.lib.tr_batch_prefill.assert_not_called()


@pytest.mark.parametrize("actual", [1, 3, 200])
def test_misreported_width(engine, actual):
    class Chunk:
        def __len__(self):
            return 2

        def __iter__(self):
            for i in range(actual):
                if i > 128:
                    pytest.fail("unbounded input read")
                yield i

    with pytest.raises(ValueError):
        engine.batch_prefill(Chunk(), 0)
    engine.lib.tr_batch_prefill.assert_not_called()

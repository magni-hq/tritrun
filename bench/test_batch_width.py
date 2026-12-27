import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tritrun.engine import Engine


@pytest.mark.parametrize("setting", [None, "32"])
@pytest.mark.parametrize("width", [None, 16, 127, 128])
def test_loaded_width(monkeypatch, setting, width):
    handle = 2**40 + 7
    lib = SimpleNamespace(tr_load=Mock(return_value=handle), tr_generate=Mock(), tr_device_bytes=Mock())
    if width is not None:
        lib.tr_batch_step_width = Mock(return_value=width)
    monkeypatch.setattr("tritrun.engine.read_meta", lambda path: {})
    monkeypatch.setattr("tritrun.engine.Tokenizer", Mock())
    monkeypatch.setattr(ctypes, "CDLL", lambda path: lib)
    if setting is None:
        monkeypatch.delenv("TR_LOWVRAM", raising=False)
    else:
        monkeypatch.setenv("TR_LOWVRAM", setting)
    engine = Engine("stub")
    monkeypatch.setenv("TR_LOWVRAM", "64")
    assert engine.batch_load_env == setting
    assert engine.batch_step_width == width
    if width is not None:
        lib.tr_batch_step_width.assert_called_once_with(handle)
        assert lib.tr_batch_step_width.argtypes == [ctypes.c_void_p]
        assert lib.tr_batch_step_width.restype is ctypes.c_int


def test_only_missing_query_uses_fallback():
    class Query:
        def __bool__(self):
            return False

        def __call__(self, handle):
            assert handle == 7
            return 32

    engine = Engine.__new__(Engine)
    engine.lib = SimpleNamespace(tr_batch_step_width=Query())
    engine.h = 7
    assert engine.batch_step_width == 32

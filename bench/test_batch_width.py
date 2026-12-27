import ctypes
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tritrun.engine import Engine


@pytest.fixture
def stub_library(monkeypatch):
    lib = SimpleNamespace(tr_load=Mock(return_value=2**40 + 7), tr_generate=Mock(), tr_device_bytes=Mock())
    monkeypatch.setattr("tritrun.engine.read_meta", lambda path: {})
    monkeypatch.setattr("tritrun.engine.Tokenizer", Mock())
    process = ctypes.CDLL(None)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: process if path is None else lib)
    yield lib
    assert process.getenv.argtypes == [ctypes.c_char_p]
    assert process.getenv.restype is ctypes.c_char_p


@pytest.mark.parametrize("setting", [None, "32"])
@pytest.mark.parametrize("width", [None, 16, 127, 128])
def test_loaded_width(monkeypatch, stub_library, setting, width):
    handle = 2**40 + 7
    lib = stub_library
    if width is not None:
        lib.tr_batch_step_width = Mock(return_value=width)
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


@pytest.mark.parametrize("raw", [None, "31", ""])
def test_legacy_snapshot_reads_native_environment(monkeypatch, stub_library, raw):
    monkeypatch.setenv("TR_LOWVRAM", "64")
    if raw is None:
        os.unsetenv("TR_LOWVRAM")
    else:
        os.putenv("TR_LOWVRAM", raw)
    engine = Engine("stub")
    assert os.getenv("TR_LOWVRAM") == "64"
    assert engine.batch_load_env == raw
    assert engine.batch_step_width is None

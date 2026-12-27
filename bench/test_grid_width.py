"""Width admission should happen before model loading on both grid CLIs."""
import argparse
import os
from unittest.mock import Mock

import pytest

from bench import decode_grid, paired_grid
from bench.grid_width import check_width


@pytest.mark.parametrize("module,flag", [(decode_grid, "--users"), (paired_grid, "--slots")])
@pytest.mark.parametrize("raw,limit", [
    (None, 128), ("-2147483648", 32), ("0", 32), ("1", 32),
    ("2", 16), ("15", 16), ("16", 16), ("17", 17), (" +96\t", 96),
    ("2147483647", 128), ("2147483648", 0), ("-2147483649", 0),
    ("00000000016", 0), ("", 0), ("1_6", 0), ("１２", 0), ("64x", 0),
])
def test_grid_width(monkeypatch, capsys, module, flag, raw, limit):
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.delenv("TR_BATCH_WIDE", raising=False)
    if raw is None:
        monkeypatch.delenv("TR_LOWVRAM", raising=False)
    else:
        monkeypatch.setenv("TR_LOWVRAM", raw)
    load = Mock()
    monkeypatch.setattr(module, "Engine", load)
    monkeypatch.setattr(module, "check", Mock())
    if limit < 128:
        with pytest.raises(SystemExit) as exc:
            module.main(["model", flag, str(max(16, limit + 1))])
        assert exc.value.code == 2
        assert "TR_LOWVRAM" in capsys.readouterr().err
        load.assert_not_called()
    if limit:
        module.main(["model", flag, str(limit)])
        load.return_value.batch_init.assert_called_once_with(limit)


@pytest.mark.skipif(os.name != "posix", reason="native getenv check uses POSIX")
@pytest.mark.parametrize("module,name,raw", [
    (decode_grid, "TR_LOWVRAM", "0"),
    (decode_grid, "TR_BATCH_EXACT", "0"),
    (decode_grid, "TR_BATCH_WIDE", "1"),
    (paired_grid, "TR_BATCH_EXACT", "0"),
    (paired_grid, "TR_BATCH_WIDE", "1"),
    (paired_grid, "TR_MMA", "0"),
    (paired_grid, "TR_MMA_TILES", "1"),
    (paired_grid, "TR_MMA_RT", "2"),
])
def test_native_only_flag(monkeypatch, capsys, module, name, raw):
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    for key in ("TR_BATCH_WIDE", "TR_MMA", "TR_MMA_TILES", "TR_MMA_RT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TR_LOWVRAM", "128")
    monkeypatch.setattr(module, "Engine", lambda *a, **kw: pytest.fail("unexpected load"))
    os.putenv(name, raw)
    try:
        with pytest.raises(SystemExit):
            module.main(["model"])
        assert f"{name} differs" in capsys.readouterr().err
    finally:
        if name in os.environ:
            os.putenv(name, os.environ[name])
        else:
            os.unsetenv(name)


@pytest.mark.parametrize("raw,width", [("0", 32), ("1", 32), ("2", 16), ("0000000096", 96)])
def test_width_boundary(monkeypatch, capsys, raw, width):
    monkeypatch.setenv("TR_LOWVRAM", raw)
    parser = argparse.ArgumentParser()
    check_width(parser, width, "--users")
    with pytest.raises(SystemExit) as exc:
        check_width(parser, width + 1, "--users")
    assert exc.value.code == 2
    assert "TR_LOWVRAM limits the step width below --users" in capsys.readouterr().err


@pytest.mark.parametrize("raw", ["+", "--1", " 1 2", "４", "00000000016"])
def test_invalid_decimal(monkeypatch, capsys, raw):
    monkeypatch.setenv("TR_LOWVRAM", raw)
    with pytest.raises(SystemExit):
        check_width(argparse.ArgumentParser(), 1, "--slots")
    assert "signed 32-bit decimal integer" in capsys.readouterr().err

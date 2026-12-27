"""Width admission should happen before model loading on both grid CLIs."""
import os
from unittest.mock import Mock

import pytest

from bench import decode_grid, paired_grid


@pytest.mark.parametrize("module,flag", [(decode_grid, "--users"), (paired_grid, "--slots")])
@pytest.mark.parametrize("raw,limit", [
    (None, 128), ("-2147483648", 32), ("0", 32), ("1", 32),
    ("2", 16), ("15", 16), ("16", 16), ("17", 17), (" +96\t", 96),
    ("2147483647", 128), ("2147483648", 0), ("-2147483649", 0),
    ("", 0), ("1_6", 0), ("１２", 0), ("64x", 0),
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
def test_native_only_width(monkeypatch, capsys):
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.delenv("TR_BATCH_WIDE", raising=False)
    monkeypatch.setenv("TR_LOWVRAM", "128")
    monkeypatch.setattr(decode_grid, "Engine", lambda *a, **kw: pytest.fail("unexpected load"))
    os.putenv("TR_LOWVRAM", "0")
    try:
        with pytest.raises(SystemExit):
            decode_grid.main(["model"])
        assert "TR_LOWVRAM differs" in capsys.readouterr().err
    finally:
        os.putenv("TR_LOWVRAM", "128")

"""Check allocation arguments before exercising the short decode probe."""
import pytest

from bench import decode_grid
from bench.test_decode_grid import ServingRecorder


@pytest.mark.parametrize("users", [32, 64, 128])
@pytest.mark.parametrize("ctx", [None, 256, 512, 1536])
def test_probe_allocation(monkeypatch, users, ctx):
    calls = []

    class Probe(ServingRecorder):
        def __init__(self, model, *, ctx, mtp):
            super().__init__()
            calls.append((model, ctx, mtp))

        def batch_init(self, capacity):
            calls.append(capacity)

    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.delenv("TR_BATCH_WIDE", raising=False)
    monkeypatch.setattr(decode_grid, "Engine", Probe)
    args = ["model", "--users", str(users), "--all-ids"]
    if ctx is not None:
        args.extend(["--ctx", str(ctx)])
    decode_grid.main(args)
    assert calls == [("model", ctx or 1536, False), users]


@pytest.mark.parametrize("ctx", ["0", "513"])
def test_invalid_probe_context(monkeypatch, ctx):
    monkeypatch.setenv("TR_BATCH_EXACT", "1")
    monkeypatch.delenv("TR_BATCH_WIDE", raising=False)
    monkeypatch.setattr(decode_grid, "Engine", lambda *a, **kw: pytest.fail("unexpected load"))
    with pytest.raises(SystemExit) as exc:
        decode_grid.main(["model", "--ctx", ctx])
    assert exc.value.code == 2

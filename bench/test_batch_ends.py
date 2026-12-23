"""Mixed greedy requests need a prediction only at the end of each slot."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tritrun.engine import Engine


@pytest.mark.parametrize("legacy", [False, True])
def test_ends_and_ordinary_calls(legacy):
    e = Engine.__new__(Engine)
    e.h = 123
    def run(handle, n, tokens, slots, positions, out, *extra):
        assert handle == e.h and n == 12
        assert list(tokens) == list(range(12))
        assert list(slots) == [2] + [1]*9 + [3, 0]
        assert list(positions) == [0] + list(range(9)) + [0, 0]
        for i in range(n):
            out[i] = 15+i
        return 0

    e.lib = SimpleNamespace(tr_batch_init=Mock(return_value=0), tr_batch_step=Mock(side_effect=run),
                            tr_batch_prefill=Mock())
    if not legacy:
        e.lib.tr_batch_step_ends = Mock(side_effect=run)
    e.batch_init(4)
    args = (list(range(12)), [2]+[1]*9+[3, 0], [0]+list(range(9))+[0, 0])
    assert e.batch_step_ends(*args) == [15]+[None]*8+[24, 25, 26]
    assert e.batch_step(*args) == list(range(15, 27))
    assert e.lib.tr_batch_step.call_count == 1 + legacy
    if not legacy:
        ends = e.lib.tr_batch_step_ends
        ends.assert_called_once()
        assert len(ends.argtypes) == len(ends.call_args.args) == 6
        ends.side_effect = None
        ends.return_value = -1
        with pytest.raises(ValueError, match="invalid batch"):
            e.batch_step_ends(*args)
        assert e.lib.tr_batch_step.call_count == 1

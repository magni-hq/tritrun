from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tritrun.engine import Engine


@pytest.mark.parametrize("width", [1, 4, 5, 8, 9, 127, 128])
@pytest.mark.parametrize("compact", [True, False])
def test_final_prompt_scores(width, compact):
    e = Engine.__new__(Engine)
    e.h, e.capacity, e.ctx = 1, 8, 256
    e.lib = SimpleNamespace(tr_vocab=Mock(return_value=3))
    tokens = list(range(width))
    scores = np.arange(width * 3, dtype=np.float32).reshape(width, 3)
    e.batch_step_logits = Mock(return_value=scores)

    def fill(handle, n, ids, slot, pos, dst):
        assert (handle, n, list(ids), slot, pos) == (1, width, tokens, 7, 128)
        for j in range(3):
            dst[j] = scores[-1, j]
        return 0

    if compact:
        e.lib.tr_batch_prefill_logits = Mock(side_effect=fill)
    row = e.batch_prefill_logits(tokens, 7, 128)
    assert row.dtype == np.float32 and row.flags.owndata
    np.testing.assert_array_equal(row, scores[-1])
    if compact:
        e.lib.tr_batch_prefill_logits.assert_called_once()
        e.batch_step_logits.assert_not_called()
        e.lib.tr_batch_prefill_logits.side_effect = None
        e.lib.tr_batch_prefill_logits.return_value = -1
        with pytest.raises(ValueError):
            e.batch_prefill_logits(tokens, 7, 128)
        e.batch_step_logits.assert_not_called()
    else:
        e.batch_step_logits.assert_called_once_with(tokens, [7]*width, range(128, 128+width))
    for slot, pos in [(8, 0), (-1, 0), (0, -1), (0, 257-width)]:
        with pytest.raises(ValueError):
            e.batch_prefill_logits(tokens, slot, pos)

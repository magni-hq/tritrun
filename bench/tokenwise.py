"""Compare mixed rows to individual decode calls, including the next step."""
import argparse
import ctypes
import hashlib

import numpy as np

from tritrun.engine import Engine


def check(engine, widths=(8, 32, 64, 128)):
    """Check an unmasked engine against single calls at each batch width."""
    engine.lib.tr_vocab.argtypes = [ctypes.c_void_p]
    vocab = engine.lib.tr_vocab(engine.h)
    if vocab <= 0:
        raise ValueError("invalid vocabulary size")

    def apply(rows, tokenwise):
        ids, logits = engine.batch_step_with_logits(*zip(*rows), tokenwise=tokenwise)
        if (len(ids) != len(rows) or logits.shape != (len(rows), vocab)
                or logits.dtype != np.float32 or not np.isfinite(logits).all()
                or any(not 0 <= i < vocab or row[i] != row.max() for i, row in zip(ids, logits))):
            raise ValueError("invalid result")
        return [(i, hashlib.sha256(row).digest()) for i, row in zip(ids, logits)]

    for width in widths:
        for repeat in sorted({1, 2, min(width, 8), min(width, 9), width - 1, width}):
            singles = width - repeat
            rows = [(73 + s, s, 0) for s in range(singles)]
            rows.extend((19 + j, singles, j) for j in range(repeat))
            prefix = []
            if repeat == 1:
                # Stagger eight users while keeping every slot live.
                rows = [(t, s, max(7 - s, 0)) for t, s, _ in rows]
                prefix = [(t + j + 1, s, j) for t, s, pos in rows for j in range(pos)]
            lengths = {s: pos + 1 for _, s, pos in rows}
            follow = [(205 + s, s, lengths[s]) for s in reversed(lengths)]
            # Both passes reset each participating slot at position zero.
            for row in prefix:
                apply([row], False)
            expected = [apply([row], False)[0] for row in rows + follow]
            for row in prefix:
                apply([row], False)
            actual = apply(rows, True) + apply(follow, True)
            for j, (ref, got) in enumerate(zip(expected, actual)):
                if ref != got:
                    raise AssertionError(f"width={width} repeat={repeat} row={j} ids={ref[0]},{got[0]}")
        print(f"width {width} matched individual decode calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    engine = Engine(args.model, ctx=512, mtp=False)
    engine.batch_init(128)
    check(engine)

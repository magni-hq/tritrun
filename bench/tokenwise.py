"""Compare mixed rows to individual decode calls, including the next step."""
import argparse
import hashlib

import numpy as np

from tritrun.engine import Engine


def check(engine, widths=(8, 32, 64, 128)):
    def apply(rows, tokenwise):
        ids, logits = engine.batch_step_with_logits(*zip(*rows), tokenwise=tokenwise)
        if (len(ids) != len(rows) or logits.ndim != 2 or len(logits) != len(rows)
                or logits.dtype != np.float32 or not np.isfinite(logits).all()):
            raise ValueError("invalid result")
        return [(i, hashlib.sha256(row).digest()) for i, row in zip(ids, logits)]

    for width in widths:
        for repeat in sorted({2, min(width, 8), min(width, 9), width - 1, width}):
            singles = width - repeat
            rows = [(73 + s, s, 0) for s in range(singles)]
            rows.extend((19 + j, singles, j) for j in range(repeat))
            follow = [(205 + s, s, repeat if s == singles else 1)
                      for s in reversed(range(singles + 1))]
            # Both passes reset each participating slot at position zero.
            expected = [apply([row], False)[0] for row in rows + follow]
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

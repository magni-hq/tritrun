"""PYTHONPATH=. TR_BATCH_EXACT=1 TR_MMA_TILES=2 python3 bench/paired_grid.py MODEL

Compare unique streams bitwise, including the last row of each tile.
"""
import argparse
import os

import numpy as np

from tritrun.engine import Engine


def check(engine):
    for width in (8, 16, 17, 32, 64, 128):
        refs = []
        for slot in range(width):
            rows = []
            for pos in range(3):
                token = 3000 + 3 * slot + pos
                row = engine.batch_step_logits([token], [slot], [pos])[0]
                if not np.isfinite(row).all():
                    raise AssertionError("nonfinite reference")
                rows.append(row.view(np.uint32).copy())
            refs.append(rows)
        for pos in range(3):
            slots = [(i + pos) % width for i in reversed(range(width))]
            tokens = [3000 + 3 * slot + pos for slot in slots]
            scores = engine.batch_step_logits(tokens, slots, [pos] * width)
            if scores.shape != (width, refs[0][0].size):
                raise AssertionError("incomplete logits")
            for slot, row in zip(slots, scores):
                np.testing.assert_array_equal(row.view(np.uint32), refs[slot][pos])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    if (os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE") == "1"
            or os.getenv("TR_MMA_TILES") != "2" or os.getenv("TR_MMA_RT", "1") != "1"):
        parser.error("use TR_BATCH_EXACT=1 TR_MMA_TILES=2 with default row tiling")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    check(engine)

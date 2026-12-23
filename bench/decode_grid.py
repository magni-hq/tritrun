"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/decode_grid.py MODEL

Check every row, including a partial final tile, against one-row logits.
Exercise reuse at position zero on each change of width. See ragged_equal.py
for independent prompts, mixed prompt tails and rotating positions.
"""
import argparse
import os

import numpy as np

from tritrun.engine import Engine


def check(engine):
    reference = []
    for width in (1, 8, 9, 16, 31, 32, 64, 127, 128):
        slots = list(reversed(range(width)))
        for position, token in enumerate((101, 239, 972)):
            scores = engine.batch_step_logits([token] * width, slots, [position] * width)
            if width == 1:
                if not np.isfinite(scores).all():
                    raise AssertionError("nonfinite reference")
                reference.append(scores[0].copy())
            for row in scores:
                np.testing.assert_array_equal(row, reference[position])
        print(f"{width} rows match one-row logits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    if os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE") == "1":
        parser.error("set TR_BATCH_EXACT=1 and leave TR_BATCH_WIDE unset")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    check(engine)

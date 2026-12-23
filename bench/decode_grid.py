"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/decode_grid.py MODEL

Use --capacity 32 on devices with less memory. The default is 128.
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
    capacity = engine.capacity
    widths = {1, 8, 9, 16, 31, 32, 64, capacity - 1, capacity}
    for width in sorted(n for n in widths if 1 <= n <= capacity):
        slots = list(reversed(range(width)))
        for position, token in enumerate((101, 239, 972)):
            scores = engine.batch_step_logits([token] * width, slots, [position] * width)
            if scores.ndim != 2 or scores.shape[0] != width or not scores.shape[1]:
                raise AssertionError(f"expected {width} logit rows, got {scores.shape}")
            if width == 1:
                if not np.isfinite(scores).all():
                    raise AssertionError("nonfinite reference")
                reference.append(scores[0].copy())
            for row in scores:
                np.testing.assert_array_equal(row, reference[position])
        print(f"{width} rows match one-row logits", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--capacity", type=int, default=128,
                        help="number of slots to allocate and maximum width to check (8..128)")
    args = parser.parse_args(argv)
    if not 8 <= args.capacity <= 128:
        parser.error("capacity must be in [8, 128]")
    if os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE") == "1":
        parser.error("set TR_BATCH_EXACT=1 and leave TR_BATCH_WIDE unset")
    # The engine silently falls back to serial tiles when mma_ok(8) is false.
    if "TR_MMA" in os.environ and os.environ["TR_MMA"] not in {
        "-1", "1", "2", "3", "4", "5", "6", "7", "8"
    }:
        parser.error("unset TR_MMA or choose a threshold from 1 to 8")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(args.capacity)
    check(engine)


if __name__ == "__main__":
    main()

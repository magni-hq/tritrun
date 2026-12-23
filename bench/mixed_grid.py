"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/mixed_grid.py MODEL

Check native greedy IDs and every float32 logit against single-stream decode.
Odd slots start one position ahead, and each width reuses previously live slots.
"""
import argparse
import os

import numpy as np

from tritrun.engine import Engine


def check(engine):
    vocab = None

    def step(tokens, slots, positions):
        nonlocal vocab
        ids, scores = engine.batch_step_with_logits(tokens, slots, positions)
        if vocab is None:
            if scores.ndim != 2 or not scores.shape[1]:
                raise AssertionError("invalid reference shape")
            vocab = scores.shape[1]
        if scores.shape != (len(slots), vocab) or scores.dtype != np.float32:
            raise AssertionError("invalid logits")
        if len(ids) != len(slots) or any(i < 0 or i >= vocab for i in ids):
            raise AssertionError("invalid greedy IDs")
        return ids, scores.view(np.uint32)

    refs = []
    for slot in range(128):
        rows = []
        token = 3000 + slot
        for pos in range(3 + slot % 2):
            ids, bits = step([token], [slot], [pos])
            if not np.isfinite(bits.view(np.float32)).all():
                raise AssertionError("nonfinite reference")
            rows.append((token, ids[0], bits[0].copy()))
            token = ids[0]
        refs.append(rows)

    def compare(slots, positions):
        rows = [refs[s][p] for s, p in zip(slots, positions)]
        ids, bits = step([r[0] for r in rows], slots, positions)
        for i, (_, expected, logits) in enumerate(rows):
            if ids[i] != expected or not np.array_equal(bits[i], logits):
                raise AssertionError(
                    f"mismatch at width {len(slots)}, slot {slots[i]}, position {positions[i]}"
                )

    for width in range(8, 129):
        ahead = list(range(1, width, 2))
        compare(ahead, [0] * len(ahead))
        for offset in range(3):
            slots = [(offset - i - 1) % width for i in range(width)]
            compare(slots, [offset + s % 2 for s in slots])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args(argv)
    if os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE", "0") != "0":
        parser.error("set TR_BATCH_EXACT=1 and disable TR_BATCH_WIDE")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    check(engine)
    print("PASS mixed positions at widths 8 through 128")


if __name__ == "__main__":
    main()

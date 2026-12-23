"""PYTHONPATH=. TR_BATCH_EXACT=1 TR_MMA_TILES=2 python3 bench/paired_grid.py MODEL

Compare unique streams bitwise, including the last row of each tile.
"""
import argparse
import ctypes
import os

import numpy as np

from tritrun.engine import Engine


def check(engine, capacity=128):
    if not 16 <= capacity <= 128:
        raise ValueError("need 16..128 slots to exercise aligned pairing")
    vocab = None
    default_tiles = "TR_MMA_TILES" not in os.environ
    launches = engine.lib.tr_paired_launches
    launches.argtypes = [ctypes.c_void_p]
    launches.restype = ctypes.c_uint

    def step(tokens, slots, positions):
        nonlocal vocab
        before = launches(engine.h)
        ids, scores = engine.batch_step_with_logits(tokens, slots, positions)
        count = ctypes.c_uint(launches(engine.h) - before).value
        # Four projections per layer. A fallback can also match every logit.
        width = len(tokens)
        paired = width % 16 == 0 or (default_tiles and width in (15, 31))
        expected = 4 * 64 if paired else 0
        if count != expected:
            raise AssertionError(f"width {width}: expected {expected} paired launches, got {count}")
        if vocab is None:
            if scores.ndim != 2 or not scores.shape[1]:
                raise AssertionError("invalid reference shape")
            vocab = scores.shape[1]
        if scores.dtype != np.float32 or scores.shape != (width, vocab):
            raise AssertionError("invalid logits")
        if len(ids) != width or any(i < 0 or i >= vocab for i in ids):
            raise AssertionError("invalid greedy IDs")
        return ids, scores

    # Position zero resets a slot. Build isolated references once and
    # reuse them for every width, including partial final tiles.
    refs = []
    for slot in range(capacity):
        rows = []
        for pos in range(3):
            token = 3000 + 3 * slot + pos
            ids, scores = step([token], [slot], [pos])
            row = scores[0]
            if not np.isfinite(row).all():
                raise AssertionError("invalid reference")
            rows.append((ids[0], row.view(np.uint32).copy()))
        refs.append(rows)
    for width in range(8, capacity + 1):
        for pos in range(3):
            slots = [(i + pos) % width for i in reversed(range(width))]
            tokens = [3000 + 3 * slot + pos for slot in slots]
            ids, scores = step(tokens, slots, [pos] * width)
            for slot, token_id, row in zip(slots, ids, scores):
                expected, bits = refs[slot][pos]
                if token_id != expected:
                    raise AssertionError(f"ID mismatch at width {width}, slot {slot}, position {pos}")
                if not np.array_equal(row.view(np.uint32), bits):
                    raise AssertionError(f"logit mismatch at width {width}, slot {slot}, position {pos}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--slots", type=int, default=128, help="maximum width to test (16..128)")
    args = parser.parse_args(argv)
    if not 16 <= args.slots <= 128:
        parser.error("--slots must be between 16 and 128")
    if (os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE", "0") != "0"
            or os.getenv("TR_MMA", "-1") != "-1"
            or os.getenv("TR_MMA_TILES", "2") != "2" or os.getenv("TR_MMA_RT", "1") != "1"):
        parser.error("use TR_BATCH_EXACT=1 and optionally TR_MMA_TILES=2 with default row tiling")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(args.slots)
    check(engine, args.slots)
    scope = "full" if args.slots == 128 else "partial"
    print(f"{scope} paired grid passed for widths 8..{args.slots} at positions 0..2")


if __name__ == "__main__":
    main()

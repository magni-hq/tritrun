"""PYTHONPATH=. TR_BATCH_EXACT=1 TR_MMA_TILES=2 python3 bench/paired_grid.py MODEL

Compare unique streams bitwise, including the last row of each tile.
"""
import argparse
import ctypes
import os

import numpy as np

from tritrun.engine import Engine


def check(engine):
    default_tiles = "TR_MMA_TILES" not in os.environ
    launches = engine.lib.tr_paired_launches
    launches.argtypes = [ctypes.c_void_p]
    launches.restype = ctypes.c_uint

    packed = engine.lib.tr_packed_launches
    packed.argtypes = [ctypes.c_void_p]
    packed.restype = ctypes.c_uint

    def step(tokens, slots, positions):
        before, prior = launches(engine.h), packed(engine.h)
        scores = engine.batch_step_logits(tokens, slots, positions)
        count = ctypes.c_uint(launches(engine.h) - before).value
        # Four projections per layer. A fallback can also match every logit.
        width = len(tokens)
        paired = width % 16 == 0 or (default_tiles and (9 <= width <= 15 or 25 <= width <= 63))
        expected = 4 * 64 if paired else 0
        if count != expected:
            raise AssertionError(f"width {width}: expected {expected} paired launches, got {count}")
        count = ctypes.c_uint(packed(engine.h) - prior).value
        expected = 256 if default_tiles and width in (8, 16, 32, 64, 128) else 0
        if count != expected:
            raise AssertionError(f"width {width}: expected {expected} packed launches, got {count}")
        return scores

    # Position zero resets a slot. Build isolated references once and
    # reuse them for every width, including partial final tiles.
    refs = []
    for slot in range(128):
        rows = []
        for pos in range(3):
            token = 3000 + 3 * slot + pos
            scores = step([token], [slot], [pos])
            if (scores.ndim != 2 or scores.shape[0] != 1 or not scores.size
                    or scores.dtype != np.float32 or not np.isfinite(scores).all()):
                raise AssertionError("invalid reference")
            rows.append(scores[0].view(np.uint32).copy())
        refs.append(rows)
    for width in range(8, 129):
        for pos in range(3):
            slots = [(i + pos) % width for i in reversed(range(width))]
            tokens = [3000 + 3 * slot + pos for slot in slots]
            scores = step(tokens, slots, [pos] * width)
            if scores.shape != (width, refs[0][0].size) or scores.dtype != np.float32:
                raise AssertionError("incomplete logits")
            for slot, row in zip(slots, scores):
                if not np.array_equal(row.view(np.uint32), refs[slot][pos]):
                    raise AssertionError(f"logit mismatch at width {width}, slot {slot}, position {pos}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args(argv)
    if (os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE", "0") != "0"
            or os.getenv("TR_MMA", "-1") != "-1"
            or os.getenv("TR_MMA_TILES", "2") != "2" or os.getenv("TR_MMA_RT", "1") != "1"):
        parser.error("use TR_BATCH_EXACT=1 and optionally TR_MMA_TILES=2 with default row tiling")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    check(engine)


if __name__ == "__main__":
    main()

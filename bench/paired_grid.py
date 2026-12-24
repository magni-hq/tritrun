"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/paired_grid.py MODEL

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
    vocab = 0
    default_tiles = "TR_MMA_TILES" not in os.environ
    launches = engine.lib.tr_paired_launches
    launches.argtypes = [ctypes.c_void_p]
    launches.restype = ctypes.c_uint

    packed = engine.lib.tr_packed_launches
    packed.argtypes = [ctypes.c_void_p]
    packed.restype = ctypes.c_uint

    def step(tokens, slots, positions):
        nonlocal vocab
        before, prior = launches(engine.h), packed(engine.h)
        ids, scores = engine.batch_step_with_logits(tokens, slots, positions)
        count = ctypes.c_uint(launches(engine.h) - before).value
        # Four projections per layer. A fallback can also match every logit.
        width = len(tokens)
        paired = (9 <= width <= 16 or width >= 25) if default_tiles else width % 16 == 0
        expected = 4 * 64 if paired else 0
        if count != expected:
            raise AssertionError(f"width {width}: expected {expected} paired launches, got {count}")
        count = ctypes.c_uint(packed(engine.h) - prior).value
        expected = 256 if default_tiles and (width == 8 or paired) else 0
        if count != expected:
            raise AssertionError(f"width {width}: expected {expected} packed launches, got {count}")
        if type(scores) is not np.ndarray:
            raise AssertionError("invalid logit array")
        if not vocab:
            if scores.shape != (1, scores.size) or not scores.size or scores.dtype != np.float32:
                raise AssertionError("invalid reference shape")
            vocab = scores.shape[1]
        if scores.dtype != np.float32 or scores.shape != (width, vocab):
            raise AssertionError("incomplete logits")
        if type(ids) is not list or len(ids) != width or any(type(i) is not int or i < 0 or i >= vocab for i in ids):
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
            row, = scores
            token_id, = ids
            if not np.isfinite(row).all():
                raise AssertionError("invalid reference")
            rows.append((token_id, row.view(np.uint32).copy()))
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
    parser.add_argument("--ctx", type=int, default=1536, help="context allocation per slot")
    args = parser.parse_args(argv)
    if args.ctx < 16:
        parser.error("--ctx must be at least 16")
    raw = os.getenv("TR_LOWVRAM")
    if raw is not None:
        raw = raw.strip(" \t\r\n\v\f")
        digits = raw[1:] if raw.startswith(("+", "-")) else raw
        if not digits.isascii() or not digits.isdecimal() or len(digits) > 10:
            parser.error("TR_LOWVRAM must be a signed 32-bit decimal integer")
        limit = int(raw)
        if not -(2**31) <= limit < 2**31:
            parser.error("TR_LOWVRAM must be a signed 32-bit decimal integer")
        if args.slots > (32 if limit <= 1 else max(16, limit)):
            parser.error("TR_LOWVRAM limits the step width below --slots")
    if not 16 <= args.slots <= 128:
        parser.error("--slots must be between 16 and 128")
    if (os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE", "0") != "0"
            or os.getenv("TR_MMA", "-1") != "-1"
            or os.getenv("TR_MMA_TILES", "2") != "2" or os.getenv("TR_MMA_RT", "1") != "1"):
        parser.error("use TR_BATCH_EXACT=1 and optionally TR_MMA_TILES=2 with default row tiling")
    engine = Engine(args.model, ctx=args.ctx, mtp=False)
    engine.batch_init(args.slots)
    check(engine, args.slots)
    scope = "full" if args.slots == 128 else "partial"
    print(f"{scope} paired grid passed for widths 8..{args.slots} at positions 0..2, ctx={args.ctx}")


if __name__ == "__main__":
    main()

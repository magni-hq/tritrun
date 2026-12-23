"""Compare compact prompt scores and continuations with full logits on a GGUF."""
import argparse

import numpy as np


def probe(engine, tokens):
    if not hasattr(engine.lib, "tr_batch_prefill_logits"):
        raise RuntimeError("rebuild the native library before testing compact scores")
    if len(tokens) < 256:
        raise ValueError("need at least 256 tokens")
    for width in (1, 4, 5, 8, 9, 15, 17, 127, 128):
        for slot in (0, 1):
            engine.batch_prefill(tokens[:128], slot)
        tail = tokens[128:128 + width]
        end = 128 + width
        ref = engine.batch_step_logits(tail, [0] * width, range(128, end))[-1].copy()
        got = engine.batch_prefill_logits(tail, 1, 128)
        if (got.shape != ref.shape or got.dtype != ref.dtype or
                not np.isfinite(ref).all() or got.tobytes() != ref.tobytes()):
            raise AssertionError(f"score mismatch at width {width}")
        token = int(ref.argmax())
        for pos in range(end, end + 4):
            a, b = [engine.batch_step([token], [s], [pos])[0] for s in (0, 1)]
            if a != b:
                raise AssertionError(f"continuation mismatch at width {width}, position {pos}")
            token = a
        print(f"width={width} scores identical, four continuation IDs matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    from tritrun.engine import Engine

    engine = Engine(args.model, ctx=512, mtp=False)
    engine.batch_init(2)
    probe(engine, engine.tok.encode("Explain how clouds form over the mountains. " * 64))

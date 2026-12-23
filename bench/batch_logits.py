"""Replay the earliest divergence from batch_equal.py at multiple widths."""
import argparse
import json

import numpy as np

from tritrun.engine import Engine


def earliest(record):
    return min((j, i) for i, (ref, got) in enumerate(zip(record["reference"], record["actual"]))
               for j, (a, b) in enumerate(zip(ref, got)) if a != b)


def probe(e, record):
    j, slot = earliest(record)
    n = record["prompt_len"]
    assert 0 < j and n + j <= e.ctx
    prompt = e.tok.encode("Write a short story about a lighthouse on island %d. " % slot)
    prompt = (prompt * (1 + n // len(prompt)))[:n]
    ref, got = record["reference"][slot], record["actual"][slot]
    # Every row starts from identical state and receives the same teacher tokens.
    # Moving the target slot within the step also detects row-dependent results.
    base = None
    for k in (1, 8, 16, 32):
        slots = [slot] + [s for s in range(32) if s != slot][:k-1]
        for s in slots:
            for p in range(0, n, 128):
                first = e.batch_prefill(prompt[p:p+128], s, p)
            assert first == ref[0]
            for i in range(j-1):
                e.batch_step([ref[i]], [s], [n+i])
        if k == 32:
            slots.sort()
        scores = e.batch_step_logits([ref[j-1]] * k, slots, [n+j-1] * k)
        assert np.isfinite(scores).all()
        row = scores[slots.index(slot)]
        if base is None:
            base = row.copy()
        a, b = np.argsort(row)[-2:][::-1]
        print(json.dumps(dict(width=k, slot=slot, token=j, expected=ref[j], observed=got[j],
                              top=[int(a), int(b)], margin=float(row[a]-row[b]),
                              expected_minus_observed=float(row[ref[j]]-row[got[j]]),
                              max_abs=float(np.abs(row-base).max()),
                              max_row_spread=float(np.abs(scores-row).max()))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("proof")
    args = parser.parse_args()
    with open(args.proof) as f:
        record = next(d for d in map(json.loads, f) if d.get("users") == 32 and not d["equal"])
    e = Engine(args.model, ctx=1280, mtp=False)
    e.batch_init(32)
    probe(e, record)

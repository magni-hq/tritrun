"""Check equal-length slot replacement with a draft head and grouped prefill.

TR_QUAD_PREFILL=1 bash build.sh
TR_GROUP_CONV=1 PYTHONPATH=. python3 bench/group_reuse.py MODEL
"""
import argparse
import random

import tritrun.engine as runtime
from tritrun.batch_mtp import BatchMTP


def check(engine, users, width, emit):
    batch = BatchMTP(engine)
    rng = random.Random(761)
    slots = [users - 1, 2, users - 3, 0][:width]
    group = engine.batch_prefill_quad if width == 4 else engine.batch_prefill_pair
    prompts = [[rng.randrange(100, 65000) for _ in range(128)] for _ in range(users + width)]
    refs = [engine.generate(p, 5, 0, [-1])[0] for p in prompts]
    if any(len(r) != 5 for r in refs):
        raise AssertionError("short single generation")
    first = [batch.prefill(p, s) for s, p in enumerate(prompts[:users])]
    if first != [r[0] for r in refs[:users]]:
        raise AssertionError("draft prompt mismatch")
    result = group(prompts[users:], slots, emit=emit)
    if result != ([r[0] for r in refs[users:]] if emit else None):
        raise AssertionError("replacement prompt mismatch")
    for s in slots:
        try:
            batch.step_chain([first[s]], [s], [128], 3)
        except ValueError:
            continue
        raise AssertionError(("obsolete draft accepted", s))
    live = [s for s in range(users) if s not in slots]
    rows = batch.step_chain([first[s] for s in live], live, [128] * len(live), 3)
    if len(rows) != len(live):
        raise AssertionError("missing responses")
    for s, row in zip(live, rows):
        if not 1 <= len(row) <= 4 or row != refs[s][1:1+len(row)]:
            raise AssertionError(("unrelated slot changed", s))
    # Supply the reference token even when the group omitted its output head.
    second = engine.batch_step([r[0] for r in refs[users:]], slots, [128] * width)
    if second != [r[1] for r in refs[users:]]:
        raise AssertionError("replacement decode mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    runtime.Tokenizer = lambda *a, **kw: None
    engine = runtime.Engine(args.model, ctx=256, mtp=True)
    engine.batch_init(128)
    if engine.batch_prefill_groups != 4:
        raise RuntimeError("requires four-way prefill")
    for users in (8, 32, 64, 128):
        for width in (2, 4):
            for emit in (False, True):
                check(engine, users, width, emit)
                print(users, width, emit, "PASS", flush=True)

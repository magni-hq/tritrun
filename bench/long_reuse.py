"""Compare fresh greedy runs to long-to-short slot reuse with live neighbors.

PYTHONPATH=. TR_KV8=0 TR_BATCH_EXACT=1 python3 bench/long_reuse.py MODEL LONG.jsonl SHORT.jsonl
Each JSON line contains an ids array. Supply 8 long and 16 short prompts for 16 slots.
"""
import argparse
import json
import random
from itertools import islice


def check(engine, long, short, tokens=256):
    n = len(long)
    if not 4 <= n <= 64 or len(short) != 2*n or tokens < 3:
        raise ValueError("need 4..64 long prompts, twice as many short prompts and >=3 outputs")
    prompts = long + short
    if not all(prompts) or len(set(map(tuple, prompts))) != len(prompts):
        raise ValueError("empty or duplicate prompts")
    if min(map(len, long)) <= max(map(len, short)):
        raise ValueError("replacement prompts must be shorter")
    refs = []
    for p in prompts:
        ids, stats = engine.generate(p, tokens, 0, [-2])
        if len(ids) != tokens or stats['drafted']:
            raise AssertionError("expected complete draft-free reference")
        refs.append(ids)
    engine.batch_init(2*n)
    streams = [[] for _ in prompts]
    rng = random.Random(213)
    slots = rng.sample(range(2*n), 2*n)
    slots.extend(slots[:n])

    def verify(i, y):
        j = len(streams[i])
        if y != refs[i][j]:
            raise AssertionError(dict(stream=i, slot=slots[i], index=j, expected=refs[i][j], actual=y))
        streams[i].append(y)

    def fill(users):
        for i in users:
            for pos in range(0, len(prompts[i]), 128):
                y = engine.batch_prefill(prompts[i][pos:pos+128], slots[i], pos)
            verify(i, y)

    def advance(users, count, reuse=False):
        for j in range(count):
            order = rng.sample(users, len(users))
            if reuse and j == 0:
                # Last row names a recycled slot at its old valid end position.
                k = order.index(2*n)
                order[k], order[-1] = order[-1], order[k]
            ss = [slots[i] for i in order]
            pp = [len(prompts[i])+len(streams[i])-1 for i in order]
            ids = [streams[i][-1] for i in order]
            if reuse and j == 0:
                try:
                    engine.batch_step(ids, ss, pp[:-1]+[len(long[0])+tokens-1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("stale position accepted")
            result = engine.batch_step(ids, ss, pp)
            if len(result) != len(order):
                raise AssertionError("wrong decode row count")
            for i, y in zip(order, result):
                verify(i, y)

    # Finish the long streams first. Keep short neighbors live across replacement.
    lead = (tokens-1)//2
    tail = tokens-1-lead
    fill(range(2*n))
    advance(range(n), lead)
    advance(range(2*n), tail)
    fill(range(2*n, 3*n))
    advance(range(n, 3*n), lead, True)
    advance(range(2*n, 3*n), tail)
    if streams != refs:
        raise AssertionError("incomplete streams")
    return dict(slots=2*n, recycled=n, reference=refs, actual=streams, equal=True)


if __name__ == '__main__':
    from tritrun.engine import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('long')
    parser.add_argument('short')
    parser.add_argument('--slots', type=int, choices=range(8, 129, 2), default=16)
    parser.add_argument('--tokens', type=int, default=256)
    args = parser.parse_args()

    def load(path, n):
        with open(path) as f:
            rows = [json.loads(line)['ids'] for line in islice(f, n)]
        if len(rows) != n:
            parser.error(f"need {n} prompts in {path}")
        return rows

    long = load(args.long, args.slots//2)
    short = load(args.short, args.slots)
    ctx = max(map(len, long + short)) + 2*args.tokens
    print(json.dumps(check(Engine(args.model, ctx=ctx, mtp=False), long, short, args.tokens)))

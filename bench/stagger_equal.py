"""Compare aligned and independent prompt offsets with one arrival per tick.

Build with TR_QUAD_PREFILL=1. Run with PYTHONPATH=. and TR_BATCH_EXACT=1.
This isolates ingestion and defers decoding until all first tokens are ready.
"""
import argparse
import json
from time import perf_counter

from pair_equal import decode
from tritrun.engine import Engine


def ingest(engine, prompts, independent):
    length = len(prompts[0])
    n = len(prompts)
    positions = [0] * n
    ids = [None] * n
    calls = 0
    start = perf_counter()
    while None in ids:
        ready = [i for i in range(min(n, calls+1)) if ids[i] is None]
        slots = []
        for s in ready[:4]:
            if not independent and positions[s] != positions[ready[0]]:
                break
            slots.append(s)
        if len(slots) == 3:
            slots.pop()
        offsets = [positions[s] for s in slots]
        chunks = [prompts[s][p:p+128] for s, p in zip(slots, offsets)]
        emit = max(offsets) + 128 == length
        if len(slots) == 1:
            args = chunks[0], slots[0], offsets[0]
            if emit:
                result = [engine.batch_prefill(*args)]
            else:
                engine.batch_prefill_prefix(*args)
                result = None
        elif len(set(offsets)) > 1:
            result = engine.batch_prefill_at(chunks, slots, offsets, emit)
        else:
            fn = engine.batch_prefill_quad if len(slots) == 4 else engine.batch_prefill_pair
            result = fn(chunks, slots, offsets[0], emit)
        for j, s in enumerate(slots):
            positions[s] += 128
            if positions[s] == length:
                ids[s] = result[j]
        calls += 1
    return ids, calls, perf_counter() - start


def check(engine, n, length):
    prompts = [[100 + (i*37+j) % 60000 for j in range(length)] for i in range(n)]
    refs = [engine.generate(p, 256, 0, [-1])[0] for p in prompts]
    if any(len(r) != 256 for r in refs):
        raise RuntimeError("short isolated run")
    for independent in (False, True, True, False):
        ids, calls, seconds = ingest(engine, prompts, independent)
        streams = decode(engine, ids, prompt_len=length)
        print(json.dumps(dict(users=n, length=length, independent=independent, calls=calls,
                              prefill_s=seconds, actual=streams, reference=refs)), flush=True)
        if streams != refs:
            raise RuntimeError("single and batch differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--users", type=int, choices=range(8, 129), default=8)
    parser.add_argument("--length", type=int, choices=(1024, 8192, 32768), default=1024)
    args = parser.parse_args()
    e = Engine(args.model, ctx=args.length+256, mtp=False)
    e.batch_init(args.users)
    for independent in (False, True):
        ingest(e, [[i]*1024 for i in range(8)], independent)
    check(e, args.users, args.length)

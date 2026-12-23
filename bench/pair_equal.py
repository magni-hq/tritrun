"""Compare paired and serial prompt ingestion with full-width decode.

TR_PAIR_PREFILL=1 bash build.sh
TR_BATCH_EXACT=1 TR_BATCH_WIDE=0 PYTHONPATH=. python3 bench/pair_equal.py MODEL [8 32 64 128]
"""
import json
import argparse
from time import perf_counter

from tritrun.engine import Engine


def prefill(engine, prompts, paired):
    ids = []
    start = perf_counter()
    for i in range(0, len(prompts), 2):
        if paired:
            for pos in range(0, 1024, 128):
                chunks = [p[pos:pos+128] for p in prompts[i:i+2]]
                # Exercise reversed slots and both output modes.
                last = engine.batch_prefill_pair(chunks[::-1], [i+1, i], pos, pos == 896)
            ids.extend(last[::-1])
        else:
            for j in (i, i+1):
                for pos in range(0, 1024, 128):
                    first = engine.batch_prefill(prompts[j][pos:pos+128], j, pos)
                ids.append(first)
    return ids, perf_counter() - start


def decode(engine, ids, steps=255):
    slots = list(range(len(ids)))
    streams = [[t] for t in ids]
    for pos in range(1024, 1024 + steps):
        tokens = engine.batch_step([streams[i][-1] for i in slots], slots, [pos]*len(slots))
        if len(tokens) != len(slots):
            raise RuntimeError("incomplete batch")
        for i, token in zip(slots, tokens):
            streams[i].append(token)
        slots.reverse()
    return streams


def check(engine, users):
    prompts = [engine.tok.encode(f"Write a short story about a lighthouse on island {i}. ")
               for i in range(users)]
    prompts = [(p * (1024 // len(p) + 1))[:1024] for p in prompts]
    if len(set(map(tuple, prompts))) != users:
        raise ValueError("tokenized prompts must be distinct")
    refs = [engine.generate(p, 256, 0, [-1])[0] for p in prompts]
    if any(len(ids) != 256 for ids in refs):
        raise RuntimeError("incomplete isolated generation")
    for paired in (False, True, True, False):
        ids, seconds = prefill(engine, prompts, paired)
        if len(ids) != users:
            raise RuntimeError("incomplete prompt batch")
        start = perf_counter()
        streams = decode(engine, ids)
        elapsed = perf_counter() - start
        print(json.dumps(dict(users=users, pair=paired, prefill_s=seconds, decode_s=elapsed,
                              total_tok_s=users * 256 / (seconds + elapsed),
                              equal=streams == refs, actual=streams, reference=refs)), flush=True)
        if streams != refs:
            raise SystemExit("greedy mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("counts", nargs="*", type=int)
    args = parser.parse_args()
    counts = args.counts or (8, 32, 64, 128)
    if any(n < 8 or n > 128 or n % 2 for n in counts):
        parser.error("paired counts must be even and in [8, 128]")
    e = Engine(args.model, ctx=1280, mtp=False)
    e.batch_init(max(counts))
    prefill(e, [[i]*1024 for i in range(2)], True)
    for count in counts:
        check(e, count)

"""Compare paired and serial prompt ingestion with full-width decode.

bash build.sh
TR_BATCH_EXACT=1 TR_BATCH_WIDE=0 PYTHONPATH=. python3 bench/pair_equal.py MODEL [8 32 64 128]
Pass --quad to compare paired and four-way prefill.
"""
import json
import argparse
from time import perf_counter

from tritrun.engine import Engine


def prefill(engine, prompts, paired, quad=False):
    length = len(prompts[0])
    if length == 0 or length % 128 or any(len(p) != length for p in prompts):
        raise ValueError("expected equal prompt lengths in complete 128-token chunks")
    ids = []
    ttft = []
    start = perf_counter()
    while len(ids) < len(prompts):
        i = len(ids)
        remaining = len(prompts) - i
        width = 4 if quad and remaining >= 4 else 2 if paired and remaining >= 2 else 1
        if width == 1:
            for pos in range(0, length, 128):
                first = engine.batch_prefill(prompts[i][pos:pos+128], i, pos)
            ttft.append(perf_counter() - start)
            ids.append(first)
            continue
        submit = engine.batch_prefill_quad if width == 4 else engine.batch_prefill_pair
        slots = list(reversed(range(i, i+width)))
        for pos in range(0, length, 128):
            chunks = [prompts[j][pos:pos+128] for j in slots]
            last = submit(chunks, slots, pos, pos + 128 == length)
        if last is None or len(last) != width:
            raise RuntimeError("incomplete prompt group")
        ttft.extend([perf_counter() - start] * width)
        ids.extend(last[::-1])
    return ids, ttft


def decode(engine, ids, steps=255, prompt_len=1024):
    slots = list(range(len(ids)))
    streams = [[t] for t in ids]
    for pos in range(prompt_len, prompt_len + steps):
        tokens = engine.batch_step([streams[i][-1] for i in slots], slots, [pos]*len(slots))
        if len(tokens) != len(slots):
            raise RuntimeError("incomplete batch")
        for i, token in zip(slots, tokens):
            streams[i].append(token)
        slots = slots[::-1]
    return streams


def check(engine, users, prompt_len, references, quad=False):
    prompts = [engine.tok.encode(f"Write a short story about a lighthouse on island {i}. ")
               for i in range(users)]
    prompts = [(p * (prompt_len // len(p) + 1))[:prompt_len] for p in prompts]
    if len(set(map(tuple, prompts))) != users:
        raise ValueError("tokenized prompts must be distinct")
    refs = []
    for p in prompts:
        key = tuple(p)
        if key not in references:
            references[key] = engine.generate(p, 256, 0, [-1])[0]
        refs.append(references[key])
    if any(len(ids) != 256 for ids in refs):
        raise RuntimeError("incomplete isolated generation")
    for candidate in (False, True, True, False):
        width = (4 if candidate else 2) if quad else (2 if candidate else 1)
        ids, ttft = prefill(engine, prompts, width >= 2, width == 4)
        seconds = ttft[-1]
        if len(ids) != users:
            raise RuntimeError("incomplete prompt batch")
        start = perf_counter()
        streams = decode(engine, ids, prompt_len=prompt_len)
        elapsed = perf_counter() - start
        print(json.dumps(dict(users=users, pair=width == 2, group=width, prefill_s=seconds, decode_s=elapsed,
                              prompt_len=prompt_len, ttft_s=ttft,
                              total_tok_s=users * 256 / (seconds + elapsed),
                              equal=streams == refs, actual=streams, reference=refs)), flush=True)
        if streams != refs:
            raise SystemExit("greedy mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("counts", nargs="*", type=int)
    parser.add_argument("--prompt-len", type=int, choices=(1024, 8192, 32768), default=1024)
    parser.add_argument("--quad", action="store_true")
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--slots", type=int, choices=range(1,129))
    args = parser.parse_args()
    counts = args.counts or (8, 32, 64, 128)
    if any(n < 8 or n > 128 for n in counts):
        parser.error("counts must be in [8, 128]")
    ctx = args.ctx if args.ctx is not None else args.prompt_len + 256
    capacity = args.slots or max(counts)
    if ctx < args.prompt_len + 256 or capacity < max(counts):
        parser.error("requested shape exceeds capacity")
    e = Engine(args.model, ctx=ctx, mtp=False)
    e.batch_init(capacity)
    prefill(e, [[i]*1024 for i in range(2)], True)
    if args.quad:
        prefill(e, [[i]*1024 for i in range(4)], True, True)
    references = {}
    for count in counts:
        check(e, count, args.prompt_len, references, args.quad)

"""Compare paired and serial prompt ingestion with full-width decode.

TR_PAIR_PREFILL=1 bash build.sh
TR_BATCH_EXACT=1 TR_BATCH_WIDE=0 PYTHONPATH=. python3 bench/pair_equal.py MODEL [8 32 64 128]
"""
import json
import argparse
from time import perf_counter

from tritrun.engine import Engine


def prefill(engine, prompts, paired):
    length = len(prompts[0]) if len(prompts) else 0
    if length == 0 or length % 128 or any(len(p) != length for p in prompts):
        raise ValueError("expected equal prompt lengths in complete 128-token chunks")
    ids = []
    ttft = []
    start = perf_counter()
    for i in range(0, len(prompts), 2):
        if paired and i+1 < len(prompts):
            for pos in range(0, length, 128):
                chunks = [p[pos:pos+128] for p in prompts[i:i+2]]
                # Exercise reversed slots and both output modes.
                last = engine.batch_prefill_pair(chunks[::-1], [i+1, i], pos, pos + 128 == length)
            ttft.extend([perf_counter() - start] * 2)
            ids.extend(last[::-1])
        else:
            for j in range(i, min(i+2, len(prompts))):
                for pos in range(0, length, 128):
                    first = engine.batch_prefill(prompts[j][pos:pos+128], j, pos)
                ttft.append(perf_counter() - start)
                ids.append(first)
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


def check(engine, users, prompt_len, references):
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
    for paired in (False, True, True, False):
        ids, ttft = prefill(engine, prompts, paired)
        seconds = ttft[-1]
        if len(ids) != users:
            raise RuntimeError("incomplete prompt batch")
        start = perf_counter()
        streams = decode(engine, ids, prompt_len=prompt_len)
        elapsed = perf_counter() - start
        print(json.dumps(dict(users=users, pair=paired, prefill_s=seconds, decode_s=elapsed,
                              prompt_len=prompt_len, ttft_s=ttft,
                              total_tok_s=users * 256 / (seconds + elapsed),
                              equal=streams == refs, actual=streams, reference=refs)), flush=True)
        if streams != refs:
            raise SystemExit("greedy mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("counts", nargs="*", type=int)
    parser.add_argument("--prompt-len", type=int, choices=(1024, 8192, 32768), default=1024)
    args = parser.parse_args()
    counts = args.counts or (8, 32, 64, 128)
    if any(n < 8 or n > 128 for n in counts):
        parser.error("counts must be in [8, 128]")
    e = Engine(args.model, ctx=args.prompt_len + 256, mtp=False)
    e.batch_init(max(counts))
    prefill(e, [[i]*1024 for i in range(2)], True)
    references = {}
    for count in counts:
        check(e, count, args.prompt_len, references)


if __name__ == "__main__":
    main()

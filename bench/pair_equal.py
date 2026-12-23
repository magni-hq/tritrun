"""Run with PYTHONPATH=. and a -DTR_PAIR_PREFILL build."""
import json
import sys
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


def check(engine, users):
    prompts = [engine.tok.encode(f"Write a short story about a lighthouse on island {i}. ")
               for i in range(users)]
    prompts = [(p * (1024 // len(p) + 1))[:1024] for p in prompts]
    refs = [engine.generate(p, 256, 0, [-1])[0] for p in prompts]
    for paired in (False, True, True, False):
        ids, seconds = prefill(engine, prompts, paired)
        streams = [[t] for t in ids]
        # Hold decode width constant to isolate the prompt path.
        for pos in range(1024, 1279):
            for i in range(0, users, 8):
                group = streams[i:i+8]
                tokens = engine.batch_step([s[-1] for s in group], list(range(i, i+8)), [pos]*8)
                for s, t in zip(group, tokens):
                    s.append(t)
        print(json.dumps(dict(users=users, pair=paired, prefill_s=seconds,
                              equal=streams == refs, actual=streams, reference=refs)), flush=True)
        if streams != refs:
            raise SystemExit("greedy mismatch")


if __name__ == "__main__":
    e = Engine(sys.argv[1], ctx=1280, mtp=False)
    e.batch_init(128)
    prefill(e, [[i]*1024 for i in range(2)], True)
    for count in map(int, sys.argv[2:] or (8, 32, 64, 128)):
        check(e, count)

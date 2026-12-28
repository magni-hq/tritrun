"""Compare each greedy stream with independent generation. Run with PYTHONPATH=."""
import argparse
import json
from time import perf_counter

from tritrun.engine import Engine


def check(engine, count, prompt_len, output_len, references=None):
    prompts = [engine.tok.encode("Write a short story about a lighthouse on island %d. " % i)
               for i in range(count)]
    prompts = [(x * (1 + prompt_len // len(x)))[:prompt_len] for x in prompts]
    if len(set(map(tuple, prompts))) != count:
        raise ValueError("prompts must be distinct")
    # Reuse only isolated results for this engine in the same sweep.
    if references is None:
        references = {}
    refs = []
    for prompt in prompts:
        key = (tuple(prompt), output_len)
        if key not in references:
            row = engine.generate(prompt, output_len, 0, [-1])[0]
            if len(row) != output_len:
                raise ValueError("short reference")
            references[key] = row
        refs.append(references[key])
    slots = list(range(count))
    start = perf_counter()
    streams = []
    ttft = []
    for slot, prompt in enumerate(prompts):
        for pos in range(0, prompt_len, 128):
            first = engine.batch_prefill(prompt[pos:pos+128], slot, pos)
        streams.append([first])
        ttft.append(perf_counter() - start)
    decode = perf_counter()
    for j in range(1, output_len):
        ids = engine.batch_step([streams[i][-1] for i in slots], slots, [prompt_len+j-1]*count)
        if len(ids) != count:
            raise ValueError("wrong decode row count")
        for i, token in zip(slots, ids):
            streams[i].append(token)
        slots.reverse()
    end = perf_counter()
    equal = streams == refs
    print(json.dumps(dict(users=count, prompt_len=prompt_len, equal=equal, reference=refs,
                          actual=streams, ttft=ttft, device_bytes=engine.device_bytes(),
                          decode_seconds=end-decode, elapsed=end-start,
                          total_tok_s=count*output_len/(end-start))), flush=True)
    if not equal:
        raise SystemExit("greedy mismatch")


def check_tiles(engine, count):
    """An invalid last row must leave all preceding slots untouched."""
    prompts = [engine.tok.encode("Count from %d to ten." % i) for i in range(count)]
    refs = [engine.generate(p, 2, 0, [-1])[0] for p in prompts]
    slots = list(reversed(range(count)))
    ids = [engine.batch_prefill(prompts[i], i) for i in slots]
    pos = [len(prompts[i]) for i in slots]
    try:
        engine.batch_step(ids, slots, pos[:-1] + [pos[-1] + 1])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a gap in the final tile")
    logits = engine.batch_step_logits(ids, slots, pos)
    second = logits.argmax(axis=1).tolist()
    actual = [[a, b] for a, b in zip(ids, second)]
    if actual != refs[::-1]:
        raise AssertionError("incorrect tile offset or partial commit")
    print(json.dumps(dict(tile_rows=count, actual=actual, reference=refs[::-1])), flush=True)


def check_mixed(engine):
    import numpy as np

    # Recycle two occupied slots, then mix one decode with a second prompt.
    a = engine.tok.encode("The capital of France is")
    b = engine.tok.encode("The square root of nine is")
    ref_a = engine.generate(a, 2, 0, [-1])[0]
    ref_b = engine.generate(b, 2, 0, [-1])[0]
    # Each prompt row predicts the next token for its own prefix.
    prefixes = [engine.generate(b[:n], 1, 0, [-1])[0][0] for n in range(1, len(b))]
    first = engine.batch_prefill(a, 7)
    ids, scores = engine.batch_step_with_logits(
        [first] + b, [7] + [1]*len(b), [len(a)] + list(range(len(b))))
    if (scores.ndim != 2 or scores.shape[0] != len(b) + 1 or not scores.shape[1]
            or scores.dtype != np.float32 or not np.isfinite(scores).all()):
        raise AssertionError("invalid mixed logits")
    if scores.argmax(axis=1).tolist() != ids:
        raise AssertionError("mixed logits disagree with greedy IDs")
    if ids[1:-1] != prefixes:
        raise AssertionError("mixed prompt prefix mismatch")
    second = engine.batch_step([ids[-1]], [1], [len(b)])[0]
    if [first, ids[0]] != ref_a or [ids[-1], second] != ref_b:
        raise SystemExit("mixed prompt or slot reuse mismatch")
    print(json.dumps(dict(mixed=True, reference=[ref_a, ref_b], actual=[[first, ids[0]], [ids[-1], second]])),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--users", type=int, choices=(8, 32, 64, 128), default=8)
    parser.add_argument("--prompt-len", type=int, choices=(1024, 8192, 32768), default=1024)
    args = parser.parse_args()
    e = Engine(args.model, ctx=args.prompt_len + 256, mtp=False)
    e.batch_init(args.users)
    check(e, 8, 16, 8)
    check_mixed(e)
    # The second chunk spans multiple convolution tiles and reads prior history.
    check(e, 8, 161, 2)
    references = {}
    for b in (8, 32, 64, 128):
        if b <= args.users:
            if b > 8:
                check_tiles(e, b - 1)
            check(e, b, args.prompt_len, 256, references)

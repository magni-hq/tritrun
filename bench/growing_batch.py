"""PYTHONPATH=. python3 bench/growing_batch.py MODEL

Keep eight streams live and admit another one after each decode. Compare
all generated IDs with isolated greedy runs, including the last prompt
prediction and the first decode after each arrival.
"""
import argparse
import json

from tritrun.engine import Engine


def check(engine, prefix=512):
    if prefix < 384 or prefix % 128:
        raise ValueError("prefix must be at least three whole 128-token chunks")
    # The original streams stay below prefix even after 241 decode steps.
    # Each later arrival starts with a shorter tail than its predecessor.
    lengths = [1, 31, 32, 33, 63, 64, 127, 128]
    lengths.extend(prefix + tail for tail in range(120, 0, -1))
    prompts, references = [], []
    for slot, length in enumerate(lengths):
        seed = engine.tok.encode(f"{slot}: Describe a lighthouse in winter. ")
        prompt = (seed * (1 + length // len(seed)))[:length]
        prompts.append(prompt)
        count = 2 * (128 - max(7, slot))
        ids = engine.generate(prompt, count, 0, [-1])[0]
        if len(ids) != count:
            raise ValueError(f"short reference for slot {slot}")
        references.append(ids)

    actual = [[] for _ in lengths]

    def record(slot, token):
        index = len(actual[slot])
        expected = references[slot][index]
        if token != expected:
            raise AssertionError(dict(slot=slot, output_index=index,
                                      position=lengths[slot] + index - 1,
                                      expected=expected, actual=token))
        actual[slot].append(token)

    def prefill(slot, end):
        for pos in range(0, end, 128):
            token = engine.batch_prefill(prompts[slot][pos:min(end, pos+128)], slot, pos)
        return token

    def step(order, arrival=None):
        tokens, slots, positions, last = [], [], [], []
        for slot in order:
            if slot == arrival:
                start = prefix
                chunk = prompts[slot][start:]
            else:
                start = lengths[slot] + len(actual[slot]) - 1
                chunk = [actual[slot][-1]]
            tokens.extend(chunk)
            slots.extend([slot] * len(chunk))
            positions.extend(range(start, start + len(chunk)))
            last.append(len(tokens) - 1)
        predictions = engine.batch_step(tokens, slots, positions)
        if len(predictions) != len(tokens):
            raise ValueError("wrong prediction count")
        for slot, row in zip(order, last):
            record(slot, predictions[row])

    order = list(reversed(range(8)))
    for slot in order:
        record(slot, prefill(slot, lengths[slot]))
    step(order)
    for slot in range(8, 128):
        prefill(slot, prefix)
        order.insert(slot // 2, slot)
        step(order, slot)
        order = order[1:] + order[:1]
        step(order)
    if actual != references:
        raise AssertionError("incomplete streams")
    return dict(lengths=lengths, actual=actual, reference=references,
                checked=sum(map(len, actual)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--prefix", type=int, default=512)
    args = parser.parse_args()
    engine = Engine(args.model, ctx=max(1280, args.prefix + 512), mtp=False)
    engine.batch_init(128)
    print(json.dumps(check(engine, args.prefix)))

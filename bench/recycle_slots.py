"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/recycle_slots.py MODEL --width 4

Width counts recycled slots. One more stream keeps decoding throughout.
Exercise prompt reset after mixed attention has written to batch scratch.
"""
import argparse
import random


def _valid_ids(ids):
    return type(ids) is list and all(type(token) is int and token >= 0 for token in ids)


def check(engine, width):
    rng = random.Random(37)
    if type(width) is not int or not 1 <= width <= 127:
        raise ValueError("width must be an integer from 1 to 127")
    guard = 64
    slots = [127, 0, 91, 13]
    slots.extend(i for i in range(1, 127) if i != guard and i not in slots)
    slots = slots[:width]
    steps = 8
    rounds = 3

    def reference(length, count):
        prompt = [rng.randrange(100, 65000) for _ in range(length)]
        ids = engine.generate(prompt.copy(), count, 0, [-1])[0]
        if not _valid_ids(ids) or len(ids) != count:
            raise AssertionError("incomplete isolated generation")
        return prompt, ids

    guard_prompt, live = reference(128, 1 + rounds * steps)
    runs = [[reference(256, steps) for _ in slots] for _ in range(rounds)]
    guard_id = engine.batch_prefill(guard_prompt, guard, 0)
    if type(guard_id) is not int or guard_id != live[0]:
        raise AssertionError("guard prefill")
    for cycle, streams in enumerate(runs):
        slots.reverse()
        for pos in (0, 128):
            chunks = [p[pos:pos+128] for p, _ in streams]
            first = [engine.batch_prefill(chunk, slot, pos)
                     for chunk, slot in zip(chunks, slots)]
        if not _valid_ids(first) or first != [ids[0] for _, ids in streams]:
            raise AssertionError(("reset or continuation", cycle, slots, first))
        for j in range(steps):
            k = cycle * steps + j
            rows = [(guard, 128+k, live[k], live[k+1])]
            if j + 1 < steps:
                rows.extend((s, 256+j, ids[j], ids[j+1])
                            for s, (_, ids) in zip(slots, streams))
            rng.shuffle(rows)
            indices, positions, tokens, expected = map(list, zip(*rows))
            got = engine.batch_step(tokens, indices, positions)
            if not _valid_ids(got) or got != expected:
                raise AssertionError(("decode", cycle, j, indices, got, expected))
    return 1 + rounds * steps * (width + 1)


if __name__ == "__main__":
    from tritrun.engine import Engine
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--width", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.width <= 127:
        parser.error("--width must be between 1 and 127")
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    print(check(engine, args.width), "IDs match independent streams")

"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/recycle_slots.py MODEL --width 4

Run with --width 1 on a plain build, 2 for paired prefill or 4 for quad.
Exercise prompt reset after mixed attention has written to batch scratch.
"""
import argparse
import random


def check(engine, width):
    rng = random.Random(37)
    slots = [127, 0, 91, 13][:width]
    guard = 64
    steps = 8
    rounds = 3

    def reference(length, count):
        prompt = [rng.randrange(100, 65000) for _ in range(length)]
        ids = engine.generate(prompt, count, 0, [-1])[0]
        if len(ids) != count:
            raise AssertionError("incomplete isolated generation")
        return prompt, ids

    guard_prompt, live = reference(128, 1 + rounds * steps)
    runs = [[reference(256, steps) for _ in slots] for _ in range(rounds)]
    if engine.batch_prefill(guard_prompt, guard, 0) != live[0]:
        raise AssertionError("guard prefill")
    for cycle, streams in enumerate(runs):
        slots.reverse()
        for pos in (0, 128):
            chunks = [p[pos:pos+128] for p, _ in streams]
            if width == 1:
                first = [engine.batch_prefill(chunks[0], slots[0], pos)]
            else:
                submit = engine.batch_prefill_pair if width == 2 else engine.batch_prefill_quad
                first = submit(chunks, slots, pos, pos == 128)
        if first != [ids[0] for _, ids in streams]:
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
            if got != expected:
                raise AssertionError(("decode", cycle, j, indices, got, expected))
    return 1 + rounds * steps * (width + 1)


if __name__ == "__main__":
    from tritrun.engine import Engine
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--width", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    engine = Engine(args.model, ctx=1536, mtp=False)
    engine.batch_init(128)
    print(check(engine, args.width), "IDs match independent streams")

"""PYTHONPATH=. python3 bench/ragged_equal.py MODEL --users 32"""
import argparse
import json

from tritrun.engine import Engine


def check(engine, users, mixed=False, steps=5, prefix=128, *, tail_slot=0):
    if not 0 <= tail_slot < users or (tail_slot and not mixed):
        raise ValueError("tail_slot must select an active slot in a mixed batch")
    # Cross KV tile and chunk boundaries. Reverse slot order and rotate
    # the order of active streams after every decode.
    lengths = [1, 31, 32, 33, 63, 64, 127, 128] + list(range(129, 129 + users - 8))
    slots = [(slot + tail_slot) % users for slot in reversed(range(users))]
    if mixed:
        lengths[-1] = prefix + 129 - users
    prompts, refs = [], []
    for i, length in enumerate(lengths):
        ids = engine.tok.encode(f"{i}: Describe a lighthouse in winter. ")
        prompt = (ids * (1 + length // len(ids)))[:length]
        prompts.append(prompt)
        ref = engine.generate(prompt, steps, 0, [-1])[0]
        if len(ref) != steps:
            raise ValueError("short reference")
        refs.append(ref)

    actual = [[] for _ in slots]

    def verify(i, token):
        j = len(actual[i])
        actual[i].append(token)
        if token != refs[i][j]:
            raise AssertionError(dict(users=users, mixed=mixed, slot=slots[i],
                                      position=lengths[i]+j-1, output_index=j,
                                      expected=refs[i][j], actual=token))

    for i, slot in enumerate(slots):
        end = prefix if mixed and i == users-1 else lengths[i]
        for start in range(0, end, 128):
            token = engine.batch_prefill(prompts[i][start:min(start+128, end)], slot, start)
        if end == lengths[i]:
            verify(i, token)

    order = list(range(users))
    widths = []
    while any(len(stream) < steps for stream in actual):
        tokens, owners, positions, outputs = [], [], [], []
        for i in order:
            if len(actual[i]) == steps:
                continue
            if actual[i]:
                chunk = [actual[i][-1]]
                start = lengths[i] + len(actual[i]) - 1
            else:
                chunk = prompts[i][prefix:]
                start = prefix
            tokens.extend(chunk)
            owners.extend([slots[i]] * len(chunk))
            positions.extend(range(start, start+len(chunk)))
            outputs.append((i, len(tokens)-1))
        prediction = engine.batch_step(tokens, owners, positions)
        if len(prediction) != len(tokens):
            raise ValueError("wrong number of predictions")
        widths.append(len(tokens))
        for i, row in outputs:
            verify(i, prediction[row])
        order = order[1:] + order[:1]
    return dict(users=users, mixed=mixed, lengths=lengths, slots=slots,
                step_widths=widths, reference=refs, actual=actual, equal=actual == refs)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--users", type=int, default=8, metavar="N",
                        help="test 8 to 128 users and smaller power-of-two widths")
    parser.add_argument("--prefix", type=int, default=128,
                        help="whole 128-token chunks before the last mixed prompt chunk")
    parser.add_argument("--full-rotation", action="store_true",
                        help="exercise every slot in every decode row at each width")
    parser.add_argument("--tail-slot", type=int, default=0,
                        help="physical slot for the long prompt at the requested mixed width only")
    args = parser.parse_args(argv)
    if not 8 <= args.users <= 128:
        parser.error("users must be between 8 and 128")
    if not 0 <= args.tail_slot < args.users:
        parser.error("tail slot must be between 0 and users - 1")
    if args.prefix < 128 or args.prefix % 128:
        parser.error("prefix must be a positive multiple of 128")
    engine = Engine(args.model, ctx=max(1280, args.prefix+256), mtp=False)
    engine.batch_init(args.users)
    widths = [n for n in (8, 16, 32, 64) if n < args.users]
    for n in widths + [args.users]:
        for mixed in (False, True):
            # A full rotation takes n decode calls. Mixed batches also
            # need an initial prompt tail and a final single-user step.
            steps = (n + 2 if mixed else n + 1) if args.full_rotation else 5
            slot = args.tail_slot if mixed and n == args.users else 0
            result = check(engine, n, mixed=mixed, steps=steps, prefix=args.prefix,
                           tail_slot=slot)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

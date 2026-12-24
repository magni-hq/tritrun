"""PYTHONPATH=. python3 bench/ragged_equal.py MODEL --users 128 --mixed-128

The extra wave keeps 128 slots resident while a 64-token prompt tail
shares the first call with 64 decoders. The other 63 resume next call.
"""
import argparse
import json

from tritrun.engine import Engine


def check(engine, users, mixed=False, steps=5, prefix=128):
    if type(users) is not int or not 1 <= users <= 128:
        raise ValueError("users must be an integer from 1 to 128")
    # Cross KV tile and chunk boundaries. Reverse slot order and rotate
    # the order of active streams after every decode.
    lengths = [1, 31, 32, 33, 63, 64, 127, 128][:users] + list(range(129, 129 + users - 8))
    slots = list(reversed(range(users)))
    decoders = 64 if users == 128 else users - 1
    if mixed:
        lengths[-1] = prefix + 128 - decoders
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
        active = order
        if mixed and not widths:
            active = order[:decoders] + [users - 1]
        for i in active:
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
    parser.add_argument("--users", type=int, choices=(8, 16, 32, 64, 128), default=8)
    parser.add_argument("--prefix", type=int, default=128,
                        help="whole 128-token chunks before the last mixed prompt chunk")
    parser.add_argument("--mixed-128", action="store_true",
                        help="include the 128-slot pause and resume wave with --users 128")
    args = parser.parse_args(argv)
    if args.mixed_128 and args.users != 128:
        parser.error("--mixed-128 requires --users 128")
    if args.prefix < 128 or args.prefix % 128:
        parser.error("prefix must be a positive multiple of 128")
    engine = Engine(args.model, ctx=max(1280, args.prefix+256), mtp=False)
    engine.batch_init(args.users)
    for n in (8, 16, 32, 64, 128):
        if n <= args.users:
            print(json.dumps(check(engine, n)), flush=True)
            if n < 128 or args.mixed_128:
                print(json.dumps(check(engine, n, mixed=True, prefix=args.prefix)), flush=True)


if __name__ == "__main__":
    main()

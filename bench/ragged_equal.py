"""PYTHONPATH=. python3 bench/ragged_equal.py MODEL --users 32"""
import argparse
import json

from tritrun.engine import Engine


def check(engine, users, mixed=False, steps=5, prefix=128, stream_prompt=0):
    # Cross KV tile and chunk boundaries. Reverse slot order and rotate
    # the order of active streams after every decode.
    lengths = [1, 31, 32, 33, 63, 64, 127, 128] + list(range(129, 129 + users - 8))
    slots = list(reversed(range(users)))
    if mixed:
        lengths[-1] = stream_prompt or (prefix + 129 - users)
    cursor = 0 if stream_prompt else prefix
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
        end = cursor if mixed and i == users-1 else lengths[i]
        for start in range(0, end, 128):
            token = engine.batch_prefill(prompts[i][start:min(start+128, end)], slot, start)
        if end == lengths[i]:
            verify(i, token)

    order = list(range(users))
    widths = []
    while any(len(stream) < steps for stream in actual):
        tokens, owners, positions, outputs = [], [], [], []
        remaining = 128 - sum(0 < len(stream) < steps for stream in actual)
        for i in order:
            if len(actual[i]) == steps:
                continue
            if actual[i]:
                chunk = [actual[i][-1]]
                start = lengths[i] + len(actual[i]) - 1
            else:
                # Give unused rows back to prefill once decoders finish.
                start = cursor
                chunk = prompts[i][start:start+remaining]
                cursor += len(chunk)
            tokens.extend(chunk)
            owners.extend([slots[i]] * len(chunk))
            positions.extend(range(start, start+len(chunk)))
            if actual[i] or cursor == lengths[i]:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--users", type=int, choices=(8, 16, 32, 64, 128), default=8)
    parser.add_argument("--prefix", type=int, default=128,
                        help="whole 128-token chunks before the last mixed prompt chunk")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--stream-prompt", type=int, default=0,
                        help="feed this entire prompt alongside decodes, replacing the prefix test")
    parser.add_argument("--mixed-only", action="store_true",
                        help="only the mixed case for the specified user count")
    args = parser.parse_args()
    if args.mixed_only and args.users == 128 and not args.stream_prompt:
        parser.error("128 users require --stream-prompt for mixed scheduling")
    if args.steps < 2 or args.stream_prompt < 0:
        parser.error("need at least two predictions and a nonnegative prompt length")
    if args.prefix < 128 or args.prefix % 128:
        parser.error("prefix must be a positive multiple of 128")
    longest = max(248, args.stream_prompt or (args.prefix+121))
    ctx = max(1280, ((longest + args.steps + 127)//128)*128)
    engine = Engine(args.model, ctx=ctx, mtp=False)
    engine.batch_init(args.users)
    for n in (8, 16, 32, 64, 128):
        if n <= args.users and (not args.mixed_only or n == args.users):
            if not args.mixed_only:
                print(json.dumps(check(engine, n, steps=args.steps)), flush=True)
            if n < 128 or args.stream_prompt:
                print(json.dumps(check(engine, n, mixed=True, steps=args.steps,
                                       prefix=args.prefix, stream_prompt=args.stream_prompt)), flush=True)

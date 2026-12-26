"""Exercise interleaved acceptance and rollback against single-stream greedy output."""
import argparse
import json
from time import perf_counter

from tritrun.batch_mtp import BatchMTP
import tritrun.engine as runtime


def check(e, prompts, n, depth=1):
    if type(depth) is not int or not 1 <= depth <= 3:
        raise ValueError("invalid draft depth")
    if not prompts or not all(prompts):
        raise ValueError("need at least one prompt and no empty prompts")
    if n < 3:
        raise ValueError("need at least three tokens for draft verification")
    users = len(prompts)
    refs = [e.generate(p, n, 0, [-2])[0] for p in prompts]
    batch = BatchMTP(e)
    actual = []
    for i, prompt in enumerate(prompts):
        for j in range(0, len(prompt), 128):
            first = batch.prefill(prompt[j:j+128], i, j)
        actual.append([first])
    slots = list(range(users))
    # Count scheduled rows independently of the binding. Depth zero is
    # ordinary decode. Every row emits one target token plus its kept prefix.
    by_depth = [0] * 4
    kept = [0] * 4
    start = perf_counter()
    first_step = True
    while slots:
        pending = slots.copy()
        for draft in range(depth, -1, -1):
            group = [i for i in pending if min(depth, n-len(actual[i])-1) == draft]
            if not group:
                continue
            pending = [i for i in pending if i not in group]
            ids = [actual[i][-1] for i in group]
            pos = [len(prompts[i])+len(actual[i])-1 for i in group]
            if first_step:
                try:
                    batch.step_chain(ids, group, pos[:-1]+[pos[-1]+1], draft)
                except ValueError:
                    pass
                else:
                    raise AssertionError("stale row accepted")
                first_step = False
            rows = batch.step_chain(ids, group, pos, draft) if draft else [[x] for x in e.batch_step(ids, group, pos)]
            if len(rows) != len(group) or any(not 1 <= len(row) <= draft + 1 for row in rows):
                raise AssertionError("invalid verified rows")
            by_depth[draft] += len(group)
            for i, row in zip(group, rows):
                kept[draft] += len(row) - 1
                actual[i].extend(row)
                if actual[i] != refs[i][:len(actual[i])]:
                    print(json.dumps(dict(slot=i, reference=refs[i], actual=actual[i])), flush=True)
                    raise AssertionError("greedy mismatch")
            slots = [i for i in slots if len(actual[i]) < n]
        slots.reverse()
    if any(len(x) != n for x in actual) or actual != refs:
        raise AssertionError("incomplete streams")
    drafted = sum(d * count for d, count in enumerate(by_depth))
    accepted = sum(kept)
    if (type(batch.drafted) is not int or type(batch.accepted) is not int
            or (drafted, accepted) != (batch.drafted, batch.accepted)
            or sum(by_depth) + accepted != users * (n - 1)):
        raise AssertionError("draft accounting mismatch")
    print(json.dumps(dict(users=users, max_draft=depth, equal=True, reference=refs, actual=actual,
                          draft_n=drafted, draft_n_accepted=accepted, acceptance_rate=accepted / drafted,
                          by_depth=by_depth, kept=kept,
                          decode_seconds=perf_counter()-start, device_bytes=e.device_bytes())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("traffic")
    parser.add_argument("users", type=int, nargs="+")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if min(args.users) < 1:
        parser.error("need at least one user per batch")
    with open(args.traffic) as f:
        prompts = [json.loads(next(f))["ids"] for _ in range(max(args.users))]
    if args.tokens < 3 or not all(prompts):
        parser.error("need three or more tokens and nonempty prompts")
    runtime.Tokenizer = lambda *a, **kw: None  # traffic is already tokenized
    e = runtime.Engine(args.model, ctx=max(map(len, prompts))+args.tokens)
    e.batch_init(max(args.users))
    for users in args.users:
        check(e, prompts[:users], args.tokens, args.depth)

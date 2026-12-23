"""Check draft slot replacement while unrelated users continue decoding."""
import argparse
import json
import random

from tritrun.batch_mtp import BatchMTP
import tritrun.engine as runtime


def check(e, batch, users):
    if not 8 <= users <= 128:
        raise ValueError("need 8..128 slots")
    rng = random.Random(8351)
    slots = list(range(users))
    refs, seen, starts = {}, {}, {}
    matched = 0
    before = batch.drafted, batch.accepted

    def verify(s, values):
        nonlocal matched
        i = len(seen[s])
        expected = refs[s][i:i+len(values)]
        if not 1 <= len(values) <= 2 or values != expected:
            raise AssertionError((s, i, expected, values))
        seen[s].extend(values)
        matched += len(values)

    def start(s, length, prefill):
        prompt = [rng.randrange(100, 65000) for _ in range(length)]
        refs[s] = e.generate(prompt, 12, 0, [-1])[0]
        if len(refs[s]) != 12:
            raise AssertionError("short reference")
        seen[s], starts[s] = [], length
        for j in range(0, length, 128):
            token = prefill(prompt[j:j+128], s, j)
        verify(s, [token])

    def args(group):
        return ([seen[s][-1] for s in group], group,
                [starts[s]+len(seen[s])-1 for s in group])

    def advance(group):
        rows = batch.step(*args(group))
        if len(rows) != len(group):
            raise AssertionError("missing draft rows")
        for s, row in zip(group, rows):
            verify(s, row)

    for s in slots:
        start(s, 1+s, batch.prefill)
    rng.shuffle(slots)
    advance(slots)
    for victim in (users-1, 0):
        rng.shuffle(slots)
        live = [s for s in slots if s != victim]
        stale = args(live+[victim])
        # Ordinary prefill overwrites the victim at the identical trunk length.
        # A position check alone cannot detect the obsolete draft cache.
        start(victim, stale[2][-1], e.batch_prefill)
        counters = batch.drafted, batch.accepted
        try:
            batch.step(*stale)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted stale draft")
        if counters != (batch.drafted, batch.accepted):
            raise AssertionError("charged rejected rows")
        advance(live)
        verify(victim, e.batch_step(*args([victim])))
        start(victim, 1 if victim else 129, batch.prefill)
        advance(slots)
    drafted, accepted = batch.drafted-before[0], batch.accepted-before[1]
    if drafted != 5*users-2 or matched != users+6+drafted+accepted:
        raise AssertionError("incorrect draft accounting")
    return dict(users=users, matched=matched, stale_rejected=2,
                drafted=drafted, accepted=accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("users", type=int, nargs="+")
    args = parser.parse_args()
    runtime.Tokenizer = lambda *a, **kw: None
    engine = runtime.Engine(args.model, ctx=256, mtp=True)
    engine.batch_init(max(args.users))
    batch = BatchMTP(engine)
    for width in args.users:
        print(json.dumps(check(engine, batch, width)), flush=True)

"""Short greedy routing check. Run with TR_BATCH_EXACT=1 TR_BATCH_WIDE=0 PYTHONPATH=. python bench/slot_routing.py MODEL.

Two waves give each slot a unique pair of second tokens. A fixed permutation
of decode responses across both waves must then be observable. This does
not establish long-context equality or detect every transient error.
"""
import argparse
import json

from tritrun.engine import Engine


def references(engine):
    """Find 12 prompt tokens whose isolated second predictions differ."""
    found = {}
    for token in range(32, 160):
        ids = engine.generate([token], 2, 0, [-1])[0]
        if len(ids) != 2 or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("invalid isolated output")
        found.setdefault(ids[1], (token, ids[0], ids[1]))
        if len(found) == 12:
            return list(found.values())
    raise ValueError("insufficient distinct second tokens for 128 slots")


def check(engine, refs, width):
    if not 8 <= width <= 128:
        raise ValueError("expected 8..128 slots")
    if len(refs) != 12 or len({row[2] for row in refs}) != 12:
        raise ValueError("ambiguous references")
    # 12 * 11 ordered pairs without self-pairs. Reusing a slot must change
    # its second prediction. Both decode waves use the same reversed order.
    slots = list(range(width))
    result = []
    for wave in range(2):
        rows = [refs[(s + wave * (1 + s // 12)) % 12] for s in slots]
        first = engine.batch_step([r[0] for r in rows], slots, [0]*width)
        if first != [r[1] for r in rows] or any(type(t) is not int for t in first):
            raise ValueError(f"prompt mismatch at width {width}, wave {wave}")
        second = engine.batch_step(first[::-1], slots[::-1], [1]*width)
        if second != [r[2] for r in reversed(rows)] or any(type(t) is not int for t in second):
            raise ValueError(f"decode mismatch at width {width}, wave {wave}")
        result.append(dict(prompts=[r[0] for r in rows], first=first, second=second[::-1]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    engine = Engine(args.model, ctx=512, mtp=False)
    refs = references(engine)
    engine.batch_init(128)
    for width in range(8, 129):
        print(json.dumps(dict(width=width, references=refs, waves=check(engine, refs, width))),
              flush=True)

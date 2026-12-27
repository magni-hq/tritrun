"""PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/decode_grid.py MODEL

Check every row, including a partial final tile, against one-row logits.
Compare distinct rotating streams with independent greedy runs.
Add --all-ids to check the ID-only path at every width from 8 to --users.
Use --mixed-ids instead to mix starts and continuations at every width.
See ragged_equal.py for independent prompts and mixed prompt tails.
"""
import argparse
import os

import numpy as np

from tritrun.engine import Engine


def validate(scores, width, vocab):
    if scores.shape != (width, vocab) or scores.dtype != np.float32:
        raise AssertionError(f"expected {width} x {vocab} float32 logits, got {scores.shape} {scores.dtype}")
    if not np.isfinite(scores).all():
        raise AssertionError("nonfinite logits")


def check_mixed_ids(engine, prompts, expected):
    # Start one prompt ahead of the full-width logits pass. Stagger three
    # groups so every measured width includes new and continuing users.
    users = len(prompts)
    owners = list(range(1, users)) + [0]
    tokens = [prompts[i] for i in owners]
    positions = [0] * users
    for tick, width in enumerate([users, users, *range(users, 7, -1)]):
        if tick:
            # Rotate within the whole group, including retired slots, so
            # live prompts remain distinct even as the batch shrinks.
            group = tick % 3
            previous = owners[group::3]
            owners[group::3] = previous[1:] + previous[:1]
            for slot in range(group, width, 3):
                tokens[slot] = prompts[owners[slot]]
                positions[slot] = 0

        slots = list(range(width))
        if tick % 2:
            # Permute within each group so a physical row changes slots
            # without inheriting the previous row's position.
            for start in range(3):
                group_slots = slots[start::3]
                # Avoid cancelling the one-slot prompt rotation when
                # there are enough slots to move two in either direction.
                shift = 2 if len(group_slots) >= 4 else 1
                slots[start::3] = group_slots[shift:] + group_slots[:shift]
        ids = engine.batch_step([tokens[s] for s in slots], slots, [positions[s] for s in slots])
        if ids != [expected[owners[s]][positions[s]] for s in slots]:
            raise AssertionError(f"mixed ID mismatch at width {width}, tick {tick}")
        for slot, token in zip(slots, ids):
            tokens[slot] = token
            positions[slot] += 1
    print(f"mixed ID widths 8..{users} match single runs", flush=True)


def check(engine, users=128, *, all_ids=False, mixed_ids=False):
    if mixed_ids and (users < 8 or all_ids):
        raise ValueError("--mixed-ids needs at least 8 users and excludes --all-ids")
    if all_ids and users < 8:
        raise ValueError("--all-ids needs at least 8 users")
    if not 1 <= users <= 128:
        raise ValueError("expected 1..128 users")
    widths = sorted({w for w in (1, 7, 8, 9, 16, 31, 32, 33, 64, 127) if w < users} | {users})
    # Only the tokenwise entry rejects a disabled native exact grid.
    probe = engine.batch_step_logits([101], [0], [0], tokenwise=True)
    vocab = engine.lib.tr_vocab(engine.h)
    if vocab <= 972:
        raise ValueError("vocabulary too small for probe tokens")
    validate(probe, 1, vocab)
    reference = []
    for width in widths:
        slots = list(reversed(range(width)))
        for position, token in enumerate((101, 239, 972)):
            scores = engine.batch_step_logits([token] * width, slots, [position] * width)
            validate(scores, width, vocab)
            if width == 1:
                reference.append(scores[0].copy())
            for row in scores:
                np.testing.assert_array_equal(row, reference[position])
        print(f"{width} rows match one-row logits", flush=True)

    # Distinct starts make row permutations visible. Always use slot zero for
    # isolated logits so the same indexing bug cannot cancel on both paths.
    steps = 3
    prompts = [101 + i for i in range(users)]
    expected = []
    isolated = np.empty((users, steps, vocab), dtype=np.float32)
    for i, prompt in enumerate(prompts):
        ids, _ = engine.generate([prompt], steps, 0, [-1])
        if len(ids) != steps:
            raise AssertionError(f"short single run for prompt {prompt}")
        expected.append(ids)
        for pos, token in enumerate([prompt] + ids[:-1]):
            scores = engine.batch_step_logits([token], [0], [pos])
            validate(scores, 1, vocab)
            isolated[i, pos] = scores[0]

    for width in widths:
        slots = list(reversed(range(width)))
        # Reused slots get new histories at each width. At full width,
        # slot i ends with prompt i for the next sweep.
        for pos in range(steps):
            owners = [(slot + width) % users for slot in slots]
            tokens = [prompts[i] if pos == 0 else expected[i][pos-1] for i in owners]
            ids, scores = engine.batch_step_with_logits(tokens, slots, [pos] * width)
            validate(scores, width, vocab)
            if ids != [expected[i][pos] for i in owners]:
                raise AssertionError(f"greedy mismatch at width {width}, position {pos}, slots {slots}")
            for row, slot in enumerate(slots):
                np.testing.assert_array_equal(scores[row], isolated[owners[row], pos],
                                              err_msg=f"width {width}, position {pos}, slot {slot}")
            slots = slots[1:] + slots[:1]
        print(f"{width} distinct streams match single IDs and one-row logits", flush=True)

    if mixed_ids:
        check_mixed_ids(engine, prompts, expected)

    if all_ids:
        # Reset at each width, then feed back the actual serving output.
        # Keep tokens paired with their slots when rotating the next call.
        for width in range(users, 7, -1):
            slots = list(reversed(range(width)))
            # Decrease the prompt offset as the reversed slot list shrinks.
            # Increasing it would keep most output rows on the same prompt.
            owners = [(slot + width - 1) % users for slot in range(width)]
            tokens = [prompts[owners[i]] for i in slots]
            for pos in range(steps):
                ids = engine.batch_step(tokens, slots, [pos] * width)
                if ids != [expected[owners[i]][pos] for i in slots]:
                    raise AssertionError(f"ID-only mismatch at width {width}, position {pos}")
                slots = slots[1:] + slots[:1]
                tokens = ids[1:] + ids[:1]
        print(f"ID-only widths 8..{users} match single runs", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--ctx", type=int, choices=(256, 512, 1536), default=1536,
                        help="allocated context per slot for this short correctness check")
    parser.add_argument("--users", type=int, default=128, help="maximum width and allocated slots")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mixed-ids", action="store_true",
                      help="restart one third of slots while the others continue at every width")
    mode.add_argument("--all-ids", action="store_true",
                      help="also compare ID-only decode at every width from 8 to --users")
    args = parser.parse_args(argv)
    if (args.all_ids or args.mixed_ids) and args.users < 8:
        parser.error("ID sweeps need at least 8 users")
    if not 1 <= args.users <= 128:
        parser.error("--users must be in 1..128")
    if os.getenv("TR_BATCH_EXACT") != "1" or os.getenv("TR_BATCH_WIDE", "0") != "0":
        parser.error("set TR_BATCH_EXACT=1 and leave TR_BATCH_WIDE unset or set it to 0")
    engine = Engine(args.model, ctx=args.ctx, mtp=False)
    engine.batch_init(args.users)
    check(engine, args.users, all_ids=args.all_ids, mixed_ids=args.mixed_ids)


if __name__ == "__main__":
    main()

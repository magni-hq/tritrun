"""Measure visible text, actual active slots and repeatability on the local service."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

import aiohttp


# Token IDs 1856 to 1983 are the first 128 in a row that each decode to visible text on their own.
# The IDs from 94 to 187 are single raw bytes: repeated, they can only ever print replacement characters.
FIRST_ID = 1856


def has_visible_text(text):
    # Broken UTF-8 can decode to a long string of replacement characters.
    return bool(text.replace("\ufffd", "").strip())


def summarize(rows, peak):
    first = sorted(r["first_text_s"] for r in rows if r["first_text_s"] is not None)
    return dict(requests=len(rows), peak_active=peak,
                missing_visible=len(rows)-len(first),
                replacement_only=sum(bool(r.get("replacement_only")) for r in rows),
                p99_first_text_s=first[math.ceil(len(rows)*0.99)-1] if len(first)==len(rows) else None,
                worst_visible_s=max(first, default=None),
                worst_completion_s=max(r["elapsed_s"] for r in rows))


async def generate(client, index, prompt_len, tokens):
    payload = dict(prompt=[FIRST_ID + index] * prompt_len, max_tokens=tokens,
                   ignore_eos=True, stream=True, stream_options={"include_usage": True}, temperature=0)
    started = monotonic()
    first = None
    chunks = []
    finish = usage = None
    async with client.post("/v1/completions", json=payload) as response:
        response.raise_for_status()
        async for line in response.content:
            if line.strip() == b"data: [DONE]":
                break
            if not line.strip():
                continue
            if not line.startswith(b"data: "):
                raise ValueError("invalid SSE event")
            event = json.loads(line[6:])
            if usage is not None:
                raise ValueError("event after usage")
            if event["choices"] == [] and finish:
                usage = event["usage"]
                continue
            choice = event["choices"][0]
            text = choice["text"]
            if first is None and has_visible_text(text):
                first = monotonic() - started
            chunks.append(text)
            finish = choice["finish_reason"]
        else:
            raise ValueError("incomplete SSE stream")
    errors = []
    if usage != dict(prompt_tokens=prompt_len, completion_tokens=tokens, total_tokens=prompt_len+tokens):
        errors.append("invalid token accounting")
    replacement_only = first is None and any("\ufffd" in text for text in chunks)
    if first is None:
        errors.append("replacement-only output" if replacement_only else "missing visible text")
    if finish != "length":
        errors.append("premature stop")
    return dict(index=index, replacement_only=replacement_only, usage=usage, errors=errors, finish=finish, events=len(chunks),
                characters=sum(map(len, chunks)), first_text_s=first, elapsed_s=monotonic()-started,
                digest=hashlib.sha256("".join(chunks).encode()).hexdigest())


async def run(out, repeats, users, prompt_len, tokens, target):
    url = "http://127.0.0.1:" + os.getenv("BONSAI_PORT", "8000")
    out.mkdir()
    failures = []
    references = {}
    async with aiohttp.ClientSession(url, connector=aiohttp.TCPConnector(limit=140),
                                     timeout=aiohttp.ClientTimeout(total=900)) as client:
        async def status():
            async with client.get("/ready") as response:
                response.raise_for_status()
                return await response.json()

        initial = await status()
        (out / "config.json").write_text(json.dumps(dict(server=initial, users=users, repeats=repeats,
            prompt_tokens=prompt_len, output_tokens=tokens, target_s=target)))
        with (out / "rows.jsonl").open("x") as rows_file, (out / "summary.jsonl").open("x") as summaries:
            for n in users:
                for trial in range(repeats):
                    pending = asyncio.gather(*(generate(client, i, prompt_len, tokens) for i in range(n)))
                    peak = 0
                    while not pending.done():
                        current = await status()
                        if current["pid"] != initial["pid"]:
                            raise RuntimeError("server restarted during validation")
                        peak = max(peak, current["active"])
                        await asyncio.sleep(0.05)
                    rows = await pending
                    for row in rows:
                        for error in row["errors"]:
                            failures.append([n, trial, row["index"], error])
                        if references.setdefault(row["index"], row["digest"]) != row["digest"]:
                            failures.append([n, trial, row["index"], "text drift"])
                        print(json.dumps(dict(row, users=n, trial=trial)), file=rows_file, flush=True)
                    summary = dict(summarize(rows, peak), trial=trial)
                    summary["diagnostic_target_missed"] = (summary["p99_first_text_s"] is None
                                                           or summary["p99_first_text_s"] > target)
                    print(json.dumps(summary), file=summaries, flush=True)
                    print(summary, flush=True)
                    if peak != n:
                        failures.append([n, trial, "active slot target missed"])
    (out / "failures.json").write_text(json.dumps(failures))
    if failures:
        raise SystemExit("load check failed, see failures.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--users", nargs="+", type=int, default=[8, 32, 64, 128])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not all(1 <= n <= 128 for n in args.users):
        parser.error("use positive repeats and 1..128 users")
    asyncio.run(run(args.out, args.repeats, args.users, 1024, 256, 5.0))

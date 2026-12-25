"""Run from repository root with python -m bench.maas MODEL.gguf prompts.json --ctx 32768."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ARMS = ("plain", "0", "3", "1", "2")


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def trial(engine, prompts, arm, n):
    results = []
    for ids in prompts:
        start = time.perf_counter()
        out, stats = engine.generate(ids, max_new=n, drafts=0 if arm == "plain" else 3, eos=[])
        elapsed = time.perf_counter() - start
        if len(out) != n or stats["decode_seconds"] <= 0:
            raise ValueError("incomplete generation")
        results.append(dict(prompt=digest(ids), output=digest(out), isl=len(ids), osl=n,
                            elapsed_s=elapsed, **stats))
    return results


def compare(rows):
    for arm in ARMS:
        ratios = []
        for batch in rows:
            ref, candidate = batch["plain"], batch[arm]
            if len(ref) != len(candidate) or any(
                (r["prompt"], r["output"], r["osl"]) != (c["prompt"], c["output"], c["osl"])
                for r, c in zip(ref, candidate)
            ):
                raise ValueError(f"token mismatch in {arm}")
            ratios.append(sum(r["elapsed_s"] for r in batch["0"]) /
                          sum(r["elapsed_s"] for r in candidate))
        yield arm, statistics.median(ratios)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompts", type=Path)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    if a.arm:
        from tritrun.engine import Engine
        engine = Engine(a.model, ctx=a.ctx, mtp=True)
        prompts = [engine.tok.chat(s) for s in json.loads(a.prompts.read_text())]
        if not prompts or a.tokens < 2:
            p.error("need prompts and at least two output tokens")
        trial(engine, prompts, a.arm, a.tokens)
        print(json.dumps(trial(engine, prompts, a.arm, a.tokens)))
        return
    if any(k.startswith("TR_SPEC_") for k in os.environ):
        p.error("clear TR_SPEC_* overrides before comparing policies")
    rows = []
    for i in range(len(ARMS)):
        batch = {}
        for arm in ARMS[i:] + ARMS[:i]:
            cmd = [sys.executable, "-m", "bench.maas", *sys.argv[1:], "--arm", arm]
            env = dict(os.environ, TR_SPEC_POLICY="0" if arm == "plain" else arm)
            batch[arm] = json.loads(subprocess.check_output(cmd, env=env, text=True).splitlines()[-1])
            print(json.dumps(dict(repeat=i, arm=arm, requests=batch[arm])), flush=True)
        rows.append(batch)
        summary = dict(compare(rows))
    print(json.dumps(dict(median_end_to_end_ratio_vs_policy0=summary)))


if __name__ == "__main__":
    main()

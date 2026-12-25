"""Run with PYTHONPATH=. TRITRUN_LIB=/absolute/path/lib.so python bench/replay_abba.py MODEL."""
import argparse
import json
import math
import os
import subprocess
import sys
from time import perf_counter

from bench.batch_equal import check
from tritrun.engine import Engine


def worker(args):
    e = Engine(args.model, ctx=args.prompt + 256, mtp=False)
    e.batch_init(args.users)
    step = e.batch_step
    times = []

    def timed(*rows):
        start = perf_counter()
        result = step(*rows)
        times.append(perf_counter() - start)
        return result

    e.batch_step = timed
    check(e, args.users, 16, 8)
    times.clear()
    check(e, args.users, args.prompt, 256, skip_prefix=os.getenv('TR_SKIP_PREFIX') == '1')
    assert len(times) == 255
    print(json.dumps({"step_p99_s": sorted(times)[math.ceil(.99 * len(times))-1]}))


def run(args):
    reference = None
    for arm in ('A1', 'B1', 'B2', 'A2'):
        env = {k: v for k, v in os.environ.items() if not k.startswith('TR_')}
        graph = arm[0] == 'B' and args.variant in ('graph', 'both')
        prefix = arm[0] == 'B' and args.variant in ('prefix', 'both')
        env.update(TR_BATCH_GRAPH=str(int(graph)), TR_SKIP_PREFIX=str(int(prefix)), TR_BATCH_GRAPH_LOG='1',
                   TR_BATCH_EXACT=str(int(args.exact)), TR_BATCH_WIDE='0', TR_KV8='0')
        r = subprocess.run([sys.executable, *sys.argv, '--worker'], env=env,
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr or 'worker failed')
        captures = r.stderr.count('batch graph captured')
        if bool(captures) != graph:
            raise SystemExit('unexpected graph coverage: ' + r.stderr[-500:])
        warm, row, timing = map(json.loads, r.stdout.splitlines())
        if not warm['equal'] or not row['equal']:
            raise SystemExit('isolated mismatch')
        actual = row.pop('actual')
        row.pop('reference')
        if reference is not None and actual != reference:
            raise SystemExit('cross-arm mismatch')
        reference = actual
        print(json.dumps(dict(row, **timing, arm=arm, captures=captures,
                              variant=args.variant, exact=args.exact, per_user=row['total_tok_s']/args.users,
                              decode_tok_s=255*args.users/row['decode_seconds'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--users', type=int, choices=[1, 8, 32, 64, 128], default=8)
    p.add_argument('--prompt', type=int, choices=[1024, 8192, 32768], default=1024)
    p.add_argument('--variant', choices=['graph','prefix','both'], default='graph')
    p.add_argument('--exact', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    (worker if args.worker else run)(args)

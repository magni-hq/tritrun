"""Summarize step_cost.cu samples. Event medians exclude embedding, prefetch
and final normalization. They should not be summed to infer stock latency.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

WIDTHS = (1, 8, 16, 32, 64, 128)
PROJECTIONS = ("mvmA", "mvmB", "mvmC", "mvmD")
COMMON = (*PROJECTIONS, "prep_norm", "prep_ssm", "prep_wo", "prep_swiglu", "attn_prep", "attn")


def summarize(file):
    samples = defaultdict(dict)
    reader = csv.DictReader(file)
    if reader.fieldnames != ["rows", "trial", "mode", "operation", "ms"]:
        raise ValueError("unexpected sample header")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(row)
        k, trial, ms = int(row["rows"]), int(row["trial"]), float(row["ms"])
        op = row["operation"]
        if k not in WIDTHS or row["mode"] != ("stock" if op == "step" else "event"):
            raise ValueError(row)
        series = samples[k, op]
        if not math.isfinite(ms) or ms < 0 or (op == "step" and ms == 0) or trial in series:
            raise ValueError(row)
        series[trial] = ms

    for k in WIDTHS:
        required = ("step", *COMMON, *(("conv+gdn",) if k <= 8 else ("gate", "conv", "gdn")))
        ops = {op for width, op in samples if width == k}
        # With tensor cores disabled the eight-row gate is a separate launch.
        allowed = set(required)
        if k == 8:
            allowed.add("gate")
        if ops - allowed:
            raise ValueError(f"unexpected operations for {k} rows: {sorted(ops - allowed)}")
        result = {"rows": k}
        for op in sorted(ops.union(required)):
            series = samples[k, op]
            if set(series) != set(range(15 if op == "step" else 9)):
                raise ValueError(f"incomplete trials for {k} rows, {op}")
            result[op] = statistics.median(series.values())
        result["projections"] = statistics.median(
            sum(samples[k, op][i] for op in PROJECTIONS) for i in range(9)
        )
        yield result


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as file:
        rows = list(summarize(file))
    fields = ["rows", "step", "projections"]
    fields += sorted(set().union(*rows).difference(fields))
    writer = csv.DictWriter(sys.stdout, fields)
    writer.writeheader()
    writer.writerows(rows)

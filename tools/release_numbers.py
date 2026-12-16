"""Write results/release.json, the numbers the README and the film read, from the raw logs.

    python tools/release_numbers.py

Decode, prefill and long context: results/release3.log (fork and tritrun in one container or machine per card, on the released
source).  Peak VRAM by context: the summary of results/integrate3.log (bench/vram.py, fork and tritrun on one machine per card).
"""
import json
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
LOG = "release3.log"
# card: section suffix in release3.log, its name in the integrate3 VRAM table
CARDS = {"T4": ("t4", "T4"), "L4": ("l4", "L4"), "A10": ("a10", "A10G"), "RTX 5090": ("5090", "RTX 5090")}


def sections(name):
    out, cur = {}, None
    for line in open(os.path.join(RES, name), encoding="utf-8"):
        if line.startswith("# "):
            cur = line[2:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line.rstrip("\n"))
    return out


def pct(a, b):
    return round(100 * (b / a - 1), 2)


def decode_row(card, lines):
    summ = json.loads(next(l for l in lines if l.startswith("SUMMARY"))[8:])
    fp = max(summ["fork_plain"]["decode_tps"], summ["fork_plain_ub64"]["decode_tps"])
    fm = max(v["decode_tps"] for k, v in summ.items() if k.startswith("fork_mtp"))
    op, om = summ["ours_plain"]["decode_tps"], summ["ours_mtp3"]["decode_tps"]
    reps = [json.loads(l.split(": ", 1)[1]) for l in lines if " ours_mtp3: " in l and l.startswith("[")]
    return {
        "gpu": card,
        "fork_plain": round(fp, 1), "ours_plain": round(op, 1), "plain_gain_pct": pct(fp, op),
        "fork_mtp": round(fm, 1), "ours_mtp": round(om, 1), "mtp_gain_pct": pct(fm, om),
        "fork_plain_vram": summ["fork_plain_ub64"]["vram_mib"], "ours_plain_vram": summ["ours_plain"]["vram_mib"],
        "fork_mtp_vram": summ["fork_mtp_p0_ub64"]["vram_mib"], "ours_mtp_vram": summ["ours_mtp3"]["vram_mib"],
        "mtp_vram_saving_pct": -pct(summ["fork_mtp_p0_ub64"]["vram_mib"], summ["ours_mtp3"]["vram_mib"]),
        "tok_per_round": round(sum(r["tok_per_round"] for r in reps) / len(reps), 2),
    }


def prefill_row(card, lines):
    rx = re.compile(r"^\[[^\]]+\] (ours|fork) mtp=0(?: ctx=\d+ peak_vram_mib=\d+)?: (.*)$")
    best = {"ours": {}, "fork": {}}
    for l in lines:
        m = rx.match(l)
        if m:
            for n, v in json.loads(m.group(2)).items():
                best[m.group(1)][n] = max(best[m.group(1)].get(n, 0), v["tps"])
    row = {"gpu": card}
    for n in ("64", "512", "2048"):
        row[f"fork_{n}"], row[f"ours_{n}"] = round(best["fork"][n]), round(best["ours"][n])
        row[f"gain_{n}_pct"] = pct(best["fork"][n], best["ours"][n])
    return row


def long_rows(card, lines):
    """mvm_steps --longs (median line of 'cur') and fork_long (llama-bench tg64 at depth) from one machine."""
    med = next(l for i, l in enumerate(lines) if l.strip().startswith("cur ") and lines[i - 1].startswith("median long-context"))
    ours = {k: float(v) for k, v in re.findall(r"(L=\d+/D\d+(?:/MiB)?) ([\d.]+)", med)}
    fork = {}
    for l in lines:
        m = re.match(r"fork KV (\w+)\s+depth\s+(\d+): tg64 ([\d.]+) tok/s\s+peak VRAM (\d+) MiB", l)
        if m:
            fork[(m.group(1), int(m.group(2)))] = (float(m.group(3)), int(m.group(4)))
    rows = []
    for L in sorted({int(k.split("/")[0][2:]) for k in ours}):
        f16, q8 = fork[("f16", L)], fork[("q8_0", L)]
        p, m = ours[f"L={L}/D0"], ours[f"L={L}/D3"]
        rows.append({"gpu": card, "L": L, "ctx_label": f"{round(L / 1000)}K",
                     "fork_f16": round(f16[0], 1), "fork_q8": round(q8[0], 1), "ours_plain": round(p, 1), "ours_mtp": round(m, 1),
                     "plain_gain_pct": pct(max(f16[0], q8[0]), p),
                     "fork_f16_mib": f16[1], "fork_q8_mib": q8[1],
                     "ours_plain_mib": int(ours[f"L={L}/D0/MiB"]), "ours_mtp_mib": int(ours[f"L={L}/D3/MiB"]),
                     "kv": "8-bit" if L + 256 > 8192 else "FP16"})
    return rows


def vram_rows():
    """Peak VRAM MiB by context from the integrate3 summary: 'card  p/m -> p/m (fork p/fork m)' for ctx 4096, 8192, 32768."""
    text = open(os.path.join(RES, "integrate3.log"), encoding="utf-8").read()
    block = text[text.index("peak VRAM MiB (vram.py"):]
    block = block[:block.index("(L4 MTP at ctx 4096")]
    rows = []
    for card, (_, name) in CARDS.items():
        line = next(l for l in block.splitlines() if l.strip().startswith(name + " ") or l.strip().startswith(name + "  "))
        trip = re.findall(r"(\d+)/(\d+) -> (\d+)/(\d+) \((\d+)/(\d+)\)", line)
        for ctx, t in zip((4096, 8192, 32768), trip):
            mp, mm, op, om, fp, fm = map(int, t)
            rows.append({"gpu": card, "ctx": ctx, "ctx_label": f"{ctx // 1024}K", "fork_plain": fp, "ours_plain": op, "fork_mtp": fm,
                         "ours_mtp": om, "mtp_saving_mib": fm - om, "plain_saving_mib": fp - op})
    return rows


def main():
    sec = sections(LOG)
    decode = [decode_row(c, sec[f"r_paired_{s}.log"]) for c, (s, _) in CARDS.items()]
    prefill = [prefill_row(c, sec[f"r_prefill_{s}.log"]) for c, (s, _) in CARDS.items()]
    long_ = [r for c, (s, _) in CARDS.items() for r in long_rows(c, sec[f"r_long_{s}.log"])]
    vram = vram_rows()
    out = {"decode": decode, "prefill": prefill, "long": long_, "vram": vram,
           "sources": {"decode": f"{LOG}: r_paired_*", "prefill": f"{LOG}: r_prefill_*", "long": f"{LOG}: r_long_*",
                       "vram": "integrate3.log: summary, peak VRAM MiB"}}
    # chart rows, one per engine and card
    out["decode_rows"] = [r for d in decode for r in (
        {"gpu": d["gpu"], "engine": "PrismML llama.cpp fork", "plain": d["fork_plain"], "mtp": d["fork_mtp"]},
        {"gpu": d["gpu"], "engine": "tritrun", "plain": d["ours_plain"], "mtp": d["ours_mtp"]})]
    out["prefill_rows"] = [r for p in prefill for r in (
        {"gpu": p["gpu"], "engine": "PrismML llama.cpp fork", "t512": p["fork_512"], "t2048": p["fork_2048"]},
        {"gpu": p["gpu"], "engine": "tritrun", "t512": p["ours_512"], "t2048": p["ours_2048"]})]
    out["long_rows"] = [r for x in long_ if x["gpu"] == "RTX 5090" for r in (
        {"ctx": x["ctx_label"], "engine": "PrismML llama.cpp fork", "plain": max(x["fork_f16"], x["fork_q8"])},
        {"ctx": x["ctx_label"], "engine": "tritrun", "plain": x["ours_plain"]})]
    out["vram_rows"] = [r for x in vram if x["gpu"] == "RTX 5090" for r in (
        {"ctx": x["ctx_label"], "engine": "PrismML llama.cpp fork", "mtp": x["fork_mtp"]},
        {"ctx": x["ctx_label"], "engine": "tritrun", "mtp": x["ours_mtp"]})]
    for k in ("decode_rows", "prefill_rows", "long_rows", "vram_rows"):   # ours first, so it takes the accent colour
        out[k].sort(key=lambda r: r["engine"] != "tritrun")
    # extremes the README quotes
    g = lambda rows, k: [r[k] for r in rows]
    out["range"] = {
        "plain_gain_min": min(g(decode, "plain_gain_pct")), "plain_gain_max": max(g(decode, "plain_gain_pct")),
        "mtp_gain_min": min(g(decode, "mtp_gain_pct")), "mtp_gain_max": max(g(decode, "mtp_gain_pct")),
        "pre512_ratio_min": round(min(p["ours_512"] / p["fork_512"] for p in prefill), 2),
        "pre512_ratio_max": round(max(p["ours_512"] / p["fork_512"] for p in prefill), 2),
        "pre2048_ratio_min": round(min(p["ours_2048"] / p["fork_2048"] for p in prefill), 2),
        "pre2048_ratio_max": round(max(p["ours_2048"] / p["fork_2048"] for p in prefill), 2),
        "vram_mtp_saving_min": min(g(vram, "mtp_saving_mib")), "vram_mtp_saving_max": max(g(vram, "mtp_saving_mib")),
        "vram_plain_saving_min": min(g(vram, "plain_saving_mib")), "vram_plain_saving_max": max(g(vram, "plain_saving_mib")),
        "mtp_ratio_5090": round(next(d for d in decode if d["gpu"] == "RTX 5090")["ours_mtp"] / next(d for d in decode if d["gpu"] == "RTX 5090")["fork_mtp"], 2),
        "long_plain_gain_min": min(g(long_, "plain_gain_pct")), "long_plain_gain_max": max(g(long_, "plain_gain_pct")),
        "tok_per_round_min": min(g(decode, "tok_per_round")), "tok_per_round_max": max(g(decode, "tok_per_round")),
    }
    top = max(long_, key=lambda r: (r["gpu"] == "RTX 5090", r["L"]))     # the longest context measured on the RTX 5090
    out["long_top"] = dict(top, fork_best=max(top["fork_f16"], top["fork_q8"]), fork_best_mib=min(top["fork_f16_mib"], top["fork_q8_mib"]))
    json.dump(out, open(os.path.join(RES, "release.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k in ("decode", "prefill", "long", "vram"):
        for r in out[k]:
            print(k, r)
    print(out["range"])


if __name__ == "__main__":
    main()

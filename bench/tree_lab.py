"""Draft-tree lab: where the verified token ranks among the MTP draft logits, per draft position (TR_SPEC_RANK=1).

Runs fixed-length drafting (TR_SPEC_FIXED=1, D drafts) over the spec_test prompt sets and prints, for each draft position k evaluated after a
correct prefix: the rank of the verified token (0 = the draft itself, 1 = the runner-up, ...), and the outcome (top-1 / top-2 / other)
by the draft's top-1 minus top-2 logit margin and by the runner-up's probability.  These decide whether verifying the runner-up as well
(a sibling in a draft tree) can pay.

modal run bench/tree_lab.py --which l4 [--d 5] [--sets orig,broad] [--env "TR_X=1"]
"""
import json, os, subprocess, sys
import modal
from spec_test import tokenize_all, build, W, _img
from modal_common import ARCHS
app = modal.App("bonsai25-drafttree-lab", image=_img.add_local_python_source("spec_test"))

CHILD = r'''
import ctypes, json, sys
cfg = json.load(open(sys.argv[1]))
lib = ctypes.CDLL(cfg["lib"])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
lib.tr_rank_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
e = lib.tr_load(cfg["w"].encode(), cfg["ctx"], 1)
res = {}
for sname, prompts in cfg["sets"].items():
    tot = [0.0] * (8 * 48); prev = (ctypes.c_double * (8 * 48))()
    lib.tr_rank_stats(e, prev); prev = list(prev)
    for t, eos in prompts:
        arr = (ctypes.c_int * len(t))(*t); out = (ctypes.c_int * (cfg["max_new"] + 8))(); st = (ctypes.c_double * 5)()
        ea = (ctypes.c_int * max(1, len(eos)))(*eos)
        lib.tr_generate(e, arr, len(t), cfg["max_new"], ea if eos else None, len(eos), cfg["D"], out, st)
    cur = (ctypes.c_double * (8 * 48))(); lib.tr_rank_stats(e, cur)
    res[sname] = [c - p for c, p in zip(cur, prev)]
print("RES", json.dumps(res), flush=True)
'''

def body(d=5, sets="orig,broad", env="", max_new=200):
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    build("/src", "/tmp/l.so", ARCHS[gname])
    toks = tokenize_all(); toks = {s: toks[s] for s in sets.split(",")}
    cfg = {"lib": "/tmp/l.so", "w": W, "ctx": 4096, "max_new": max_new, "D": d, "sets": toks}
    json.dump(cfg, open("/tmp/c.json", "w")); open("/tmp/child.py", "w").write(CHILD)
    envd = {**os.environ, "TR_SPEC_FIXED": "1", "TR_SPEC_RANK": "1", **dict(x.split("=", 1) for x in env.split(",") if x)}
    o = subprocess.run([sys.executable, "/tmp/child.py", "/tmp/c.json"], capture_output=True, text=True, env=envd)
    line = [l for l in o.stdout.splitlines() if l.startswith("RES")]
    if not line: print(o.stdout[-2000:], o.stderr[-4000:]); raise SystemExit("child failed")
    res = json.loads(line[0][4:])
    print(gname, "D", d, "env", env, flush=True)
    for s, v in res.items():
        print(f"== set {s}: per draft position k (evaluated after a correct prefix)")
        for k in range(d):
            R = v[k * 48:(k + 1) * 48]; n = sum(R[:6])
            if not n: continue
            print(f"  k={k + 1} n={n:.0f} rank 0/1/2/3/4-7/8+: " + " ".join(f"{x / n:.3f}" for x in R[:6]) +
                  f"   P(top2 | top1 wrong) {R[1] / max(1, n - R[0]):.3f}")
            print("     by margin <0.5/<1/<2/<4/>=4 (n: top1 top2 other): " + "  ".join(
                f"{sum(R[6 + 3 * b:9 + 3 * b]):.0f}: {R[6 + 3 * b]:.0f} {R[7 + 3 * b]:.0f} {R[8 + 3 * b]:.0f}" for b in range(5)))
            print("     by p2 <.05/<.1/<.2/<.3/>=.3 (n: top1 top2 other): " + "  ".join(
                f"{sum(R[21 + 3 * b:24 + 3 * b]):.0f}: {R[21 + 3 * b]:.0f} {R[22 + 3 * b]:.0f} {R[23 + 3 * b]:.0f}" for b in range(5)))

OPT = dict(volumes={"/w": modal.Volume.from_name("bonsai25-engine")}, timeout=3600, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(**kw): body(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): body(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): body(**kw)

@app.local_entrypoint()
def main(which: str = "l4", d: int = 5, sets: str = "orig,broad", env: str = "", max_new: int = 200):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(d=d, sets=sets, env=env, max_new=max_new) for w in which.split(",")]
    for h in hs: h.get()

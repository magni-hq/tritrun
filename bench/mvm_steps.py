"""Real-step A/B of engine builds in one container: median K=1/2/4/8 step time (tr_step_split, CUDA graphs) per build, in interleaved
rounds.  Kernel labs on cycled copies of one matrix mislead on large-L2 cards, so build-time variants are judged on whole decode steps.
--decode: decode-only tok/s of greedy generation instead (paired.py's prompts, 200 new tokens, plain and with 3 MTP drafts).
BENCH_D=<n> in a variant's environment: n drafts (the adaptive maximum) instead of 3.
--longs 4096,16384: long context instead: a prompt of L tokens (paired.py's prompts repeated), then 64 decoded tokens, decode-only tok/s
          plain and with 3 MTP drafts (context L + 256, one process per L).

Modal:  BASE_SRC=<dir with main's src> modal run bench/mvm_steps.py --which t4,a10 --variants "base=base:;cur=src:;q3=src:-DPARTS_Q=3"
        flags that are NAME=VALUE (no leading '-') set the engine environment of that variant instead: "dp4a=src:TR_MMA=0"
local:  PYTHONPATH=bench/vast:bench python bench/mvm_steps.py [--decode] "base=base:" "cur=src:" ...   (src = /src, base = /src_base)
"""
import json, os, subprocess, sys
import modal
from modal_common import VOL, GGUF, image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
if os.environ.get("OLD_SRC"): _img = _img.add_local_dir(os.environ["OLD_SRC"], "/src_old")   # a third build: "old=old:"
app = modal.App("bonsai25-mvm-steps", image=_img)
W = f"/w/{GGUF}"
CHILD = r'''
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
D = ctypes.POINTER(ctypes.c_double)
lib.tr_step_split.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, D]
e = lib.tr_load(sys.argv[2].encode(), 4096, 1)
o = (ctypes.c_double * 2)()
res = []
for K in [int(k) for k in sys.argv[4].split(",")]:
    pos = 200; tot = []
    for i in range(int(sys.argv[3]) + 8):
        lib.tr_step_split(e, (ctypes.c_int * K)(*[3000 + i * 7 + q for q in range(K)]), K, pos, o); pos += K
        if i >= 8: tot.append(o[1])
    tot.sort(); res.append(f"{K} {tot[len(tot) // 2]:.4f}")
print("RES", " ".join(res), flush=True)
'''
DECODE = r'''
import ctypes, json, sys
import os; toks = json.load(open("/tmp/toks.json")); D = int(sys.argv[3]); D = int(os.environ.get("BENCH_D", D)) if D else 0
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
e = lib.tr_load(sys.argv[2].encode(), 4096, 1 if D > 0 else 0)
n = 0; dec = 0.0
for t in toks:
    arr = (ctypes.c_int * len(t))(*t); out = (ctypes.c_int * 208)(); st = (ctypes.c_double * 5)()
    m = lib.tr_generate(e, arr, len(t), 200, None, 0, D, out, st); n += m - 1; dec += st[4]
import subprocess
vram = subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, text=True).split()[0]
print("RES", D, "%.3f" % (n / dec), "vram_mib", vram, flush=True)
'''
LONG = r'''
import ctypes, json, sys
import os; src = sum(json.load(open("/tmp/toks.json")), []); L = int(sys.argv[3]); D = int(sys.argv[4]); D = int(os.environ.get("BENCH_D", D)) if D else 0
toks = (src * (L // len(src) + 1))[:L]
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
e = lib.tr_load(sys.argv[2].encode(), L + 256, 1 if D > 0 else 0)
arr = (ctypes.c_int * L)(*toks); out = (ctypes.c_int * 80)(); st = (ctypes.c_double * 5)()
m = lib.tr_generate(e, arr, L, 64, None, 0, D, out, st)
import subprocess
vram = subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, text=True).split()[0]
print("RES", D, "%.3f" % ((m - 1) / st[4]), "rounds %d drafts/round %.2f accepted/round %.2f" % (st[0], st[2] / max(1, st[0]), st[1] / max(1, st[0])), "vram_mib", vram, flush=True)
'''
PROMPTS = ["Implement quicksort in Python and explain its complexity.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "A train leaves at 3pm travelling 60 mph; another leaves at 4pm at 80 mph on the same track. When does the second catch the first? Show your work.",
           "Summarise the main causes of the French Revolution in five bullet points."]

def tokenize():
    ls = subprocess.check_output("find /opt/prism -name llama-tokenize -type f | head -1", shell=True, text=True).strip()
    toks = []
    for q in PROMPTS:
        o = subprocess.run(f"LD_LIBRARY_PATH={os.path.dirname(ls)} {ls} -m {W} -p {json.dumps(q)} --ids 2>/dev/null", shell=True, capture_output=True, text=True).stdout
        toks.append(json.loads(o.strip().splitlines()[-1]))
    json.dump(toks, open("/tmp/toks.json", "w"))

VENV, SO = {}, {}                                  # per variant: engine environment, library

def child(n, decode, steps, ks, longs=""):
    """one measurement of build n: {K or D: value}"""
    env = {**os.environ, **VENV.get(n, {})}
    if longs:
        r = {}
        for L in longs.split(","):
            for D in (0, 3):
                p = subprocess.run([sys.executable, "/tmp/long_child.py", SO[n], W, L, str(D)], capture_output=True, text=True, env=env)
                line = [l for l in p.stdout.splitlines() if l.startswith("RES")]
                if not line: print(n, "FAILED", L, D, p.stdout[-500:], p.stderr[-1500:], flush=True); continue
                r[f"{L}/D{D}"] = float(line[0].split()[2])
                if "vram_mib" in line[0]: r[f"{L}/D{D}/MiB"] = float(line[0].split()[-1])
                if D and "TR_SPEC_TRACE" in env:            # drafts/accepted of each round
                    tr = [l.split() for l in p.stderr.splitlines() if l.startswith("spec pos")]
                    print(f"  {n} L={L} trace (drafts/accepted) " + " ".join(f"{t[6]}/{t[t.index('a') + 1]}" + (f"+{t[t.index('leaves') + 1]}" if 'leaves' in t and t[t.index('leaves') + 1] != '0' else "") for t in tr), flush=True)
                if D: print(f"  {n} L={L} {line[0]}", flush=True)
        return r
    if decode:
        r = {}
        for D in (0, 3):
            p = subprocess.run([sys.executable, "/tmp/decode_child.py", SO[n], W, str(D)], capture_output=True, text=True, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("RES")]
            if not line: print(n, "FAILED", p.stdout[-500:], p.stderr[-1500:], flush=True); return {}
            r[D] = float(line[0].split()[2])
            if "vram_mib" in line[0]: r[f"vram{D}"] = float(line[0].split()[4])
        return r
    p = subprocess.run([sys.executable, "/tmp/steps_child.py", SO[n], W, str(steps), ks], capture_output=True, text=True, env=env)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES")]
    if not line: print(n, "FAILED", p.stdout[-500:], p.stderr[-1500:], flush=True); return {}
    f = line[0].split()[1:]
    return {int(f[i]): float(f[i + 1]) for i in range(0, len(f), 2)}

def run(variants, rounds=3, steps=40, ks="1,2,4,8", decode=False, longs=""):
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[gname]
    vs = []
    for a in variants:
        name, rest = a.split("=", 1); src, flags = rest.split(":", 1)
        nv = " ".join(f for f in flags.split() if f.startswith("-"))
        VENV[name] = dict(f.split("=", 1) for f in flags.split() if not f.startswith("-") and "=" in f)
        vs.append((name, {"src": "/src", "base": "/src_base", "old": "/src_old"}.get(src, src) + "/engine.cu", nv))
    open("/tmp/steps_child.py", "w").write(CHILD); open("/tmp/decode_child.py", "w").write(DECODE); open("/tmp/long_child.py", "w").write(LONG)
    if decode or longs: tokenize()
    builds = {}                                    # one build per (source, nvcc flags)
    for n, s, fl in vs: SO[n] = builds.setdefault((s, fl), f"/tmp/s_{len(builds)}.so")
    ps = [(so, subprocess.Popen(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math {fl} -shared -Xcompiler -fPIC -o {so} {s}", shell=True,
                                stderr=subprocess.PIPE, text=True)) for (s, fl), so in builds.items()]
    for so, p in ps:
        err = p.communicate()[1]
        if p.returncode: print("BUILD FAILED", so, err[-2000:], flush=True); return
    print(f"===== {gname}", flush=True)
    tag, unit = ("L", "long-context decode tok/s") if longs else (("D", "decode tok/s") if decode else ("K", "step ms"))
    res = {n: {} for n, _, _ in vs}
    for r in range(rounds):
        for n, _, _ in (vs if r % 2 == 0 else vs[::-1]):
            m = child(n, decode, steps, ks, longs)
            for k, v in m.items(): res[n].setdefault(k, []).append(v)
            print(f"round {r} {n:12s} " + "  ".join(f"{tag}={k} {v:.3f}" for k, v in m.items()), flush=True)
    print(f"median {unit} [{gname}]:", flush=True)
    for n, _, _ in vs:
        print(f"  {n:12s} " + "  ".join(f"{tag}={k} {sorted(v)[len(v) // 2]:.3f}" for k, v in sorted(res[n].items(), key=lambda kv: str(kv[0]))), flush=True)

OPT = dict(volumes={"/w": VOL}, timeout=3600, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(variants, rounds, ks, decode, longs=""): run(variants, rounds, ks=ks, decode=decode, longs=longs)
@app.function(gpu="L4", **OPT)
def l4(variants, rounds, ks, decode, longs=""): run(variants, rounds, ks=ks, decode=decode, longs=longs)
@app.function(gpu="A10", **OPT)
def a10(variants, rounds, ks, decode, longs=""): run(variants, rounds, ks=ks, decode=decode, longs=longs)

@app.local_entrypoint()
def main(which: str = "t4", variants: str = "base=base:;cur=src:", rounds: int = 3, ks: str = "1,2,4,8", decode: bool = False, longs: str = ""):
    v = [x for x in variants.split(";") if x]
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(v, rounds, ks, decode, longs) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:400])

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: next((x.split("=", 1)[1] for x in a if x.startswith(f"--{k}=")), d)
    run([x for x in a if not x.startswith("--")], rounds=int(opt("rounds", 3)), ks=opt("ks", "1,2,4,8"), decode="--decode" in a, longs=opt("longs", ""))

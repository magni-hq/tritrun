"""Real-step A/B of engine builds in one container: median K=1/2/4/8 step time (tr_step_split, CUDA graphs) per build, in interleaved
rounds.  Kernel labs on cycled copies of one matrix mislead on large-L2 cards, so build-time variants are judged on whole decode steps.

Modal:  BASE_SRC=<dir with main's src> modal run bench/mvm_steps.py --which t4,a10 --variants "base=base:;cur=src:;q3=src:-DPARTS_Q=3"
local:  PYTHONPATH=bench/vast:bench python bench/mvm_steps.py "base=base:" "cur=src:" ...      (src = /src, base = /src_base)
"""
import os, subprocess, sys
import modal
from modal_common import VOL, GGUF, image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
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

def run(variants, rounds=3, steps=40, ks="1,2,4,8"):
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[gname]
    vs = []
    for a in variants:
        name, rest = a.split("=", 1); src, flags = rest.split(":", 1)
        vs.append((name, {"src": "/src", "base": "/src_base"}.get(src, src) + "/engine.cu", flags))
    open("/tmp/steps_child.py", "w").write(CHILD)
    ps = [subprocess.Popen(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math {fl} -shared -Xcompiler -fPIC -o /tmp/s_{n}.so {s}", shell=True,
                           stderr=subprocess.PIPE, text=True) for n, s, fl in vs]
    for (n, _, _), p in zip(vs, ps):
        err = p.communicate()[1]
        if p.returncode: print("BUILD FAILED", n, err[-2000:], flush=True); return
    print(f"===== {gname}", flush=True)
    res = {n: {} for n, _, _ in vs}
    for r in range(rounds):
        for n, _, _ in (vs if r % 2 == 0 else vs[::-1]):
            p = subprocess.run([sys.executable, "/tmp/steps_child.py", f"/tmp/s_{n}.so", W, str(steps), ks], capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RES")]
            if not line: print(n, "FAILED", p.stdout[-500:], p.stderr[-1500:], flush=True); continue
            f = line[0].split()[1:]
            for i in range(0, len(f), 2): res[n].setdefault(int(f[i]), []).append(float(f[i + 1]))
            print(f"round {r} {n:12s} " + "  ".join(f"K={f[i]} {float(f[i + 1]):.3f}" for i in range(0, len(f), 2)), flush=True)
    print(f"median step ms [{gname}]:", flush=True)
    for n, _, _ in vs:
        print(f"  {n:12s} " + "  ".join(f"K={K} {sorted(v)[len(v) // 2]:.3f}" for K, v in sorted(res[n].items())), flush=True)

OPT = dict(volumes={"/w": VOL}, timeout=3600, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(variants, rounds, ks): run(variants, rounds, ks=ks)
@app.function(gpu="L4", **OPT)
def l4(variants, rounds, ks): run(variants, rounds, ks=ks)
@app.function(gpu="A10", **OPT)
def a10(variants, rounds, ks): run(variants, rounds, ks=ks)

@app.local_entrypoint()
def main(which: str = "t4", variants: str = "base=base:;cur=src:", rounds: int = 3, ks: str = "1,2,4,8"):
    v = [x for x in variants.split(";") if x]
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(v, rounds, ks) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:400])

if __name__ == "__main__":
    run(sys.argv[1:])

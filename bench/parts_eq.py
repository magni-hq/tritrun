"""Bit-identity of two engine builds: logits of every position for steps of 1, 2, 4 and 8 tokens (all rows), build A vs build B.

A fused change that keeps every summation order must give max|diff| 0.0 against the build it replaces, at every step width.
Modal:  BASE_SRC=<dir with main's src> modal run bench/persist_eq.py --which a10,t4
local:  PYTHONPATH=bench/vast:bench python bench/persist_eq.py        (rented machine: /src and /src_base)
EQ_ENV="TR_FOLD=1,4,4,4;TR_PARTS=0,28,0,28" sets the engine environment of build B (the current source); entries separated by ";".
"cur vs cur K=1" is the bit-identity of steps of 2, 3, 4 and 8 tokens with 1-token steps of the same build (must be 0).
"""
import os, subprocess, sys
import modal
from modal_common import VOL, GGUF, image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-parts-eq", image=_img)
W = f"/w/{GGUF}"
CHILD = r'''
import ctypes, sys
import numpy as np
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_eval_all.restype = ctypes.c_int
lib.tr_eval_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
lib.tr_reset.argtypes = [ctypes.c_void_p]
e = lib.tr_load(sys.argv[2].encode(), 4096, 1)
V = 248320; N = int(sys.argv[4])
toks = [1024 + (i * 37) % 4000 for i in range(N)]
buf = (ctypes.c_float * (V * 8))()
out = {}
for kk in (1, 2, 3, 4, 8):                      # logits of every returned row (the last rows of a step), NaN where not returned
    lib.tr_reset(e); p = 0; L = np.full((N, V), np.nan, np.float32)
    while p + kk <= N:
        r = lib.tr_eval_all(e, (ctypes.c_int * kk)(*toks[p:p + kk]), kk, p, buf)
        L[p + kk - r:p + kk] = np.frombuffer(buf, dtype=np.float32)[: V * r].reshape(r, V); p += kk
    out[f"K{kk}"] = L
np.savez(sys.argv[3], **out)
print("DONE", flush=True)
'''

def run(n=64):
    import numpy as np
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[gname]
    open("/tmp/eq_child.py", "w").write(CHILD)
    builds = {"base": "/src_base/engine.cu", "cur": "/src/engine.cu"}
    reuse = os.environ.get("EQ_REUSE") == "1"                # keep the libraries of a previous run (same sources)
    ps = {k: subprocess.Popen(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -shared -Xcompiler -fPIC -Xptxas -v -o /tmp/eq_{k}.so {s}",
                              shell=True, stderr=subprocess.PIPE, text=True) for k, s in builds.items() if not (reuse and os.path.exists(f"/tmp/eq_{k}.so"))}
    for k, p in ps.items():
        err = p.communicate()[1]
        if p.returncode: print("BUILD FAILED", k, err[-3000:], flush=True); return
        if k == "cur":                                 # registers / spills of the narrow matmul kernels
            lines = err.splitlines()
            for i, l in enumerate(lines):
                if "Compiling entry" in l and ("mvm_vec_kernel" in l or "mvm_mma" in l):
                    name = l.split("'")[1] if "'" in l else l
                    info = " | ".join(x.strip() for x in lines[i + 1:i + 4] if "registers" in x or "spill" in x)
                    print("PTXAS", name[:60], info[-160:], flush=True)
    print(f"===== {gname}", flush=True)
    env_b = {**os.environ, **dict(kv.split("=", 1) for kv in filter(None, os.environ.get("EQ_ENV", "").split(";")))}
    for k in builds:
        r = subprocess.run([sys.executable, "/tmp/eq_child.py", f"/tmp/eq_{k}.so", W, f"/tmp/eq_{k}.npz", str(n)], capture_output=True, text=True,
                           env=env_b if k == "cur" else os.environ)
        if "DONE" not in r.stdout: print(k, "FAILED", r.stdout[-800:], r.stderr[-2500:], flush=True); return
    a, b = np.load("/tmp/eq_base.npz"), np.load("/tmp/eq_cur.npz")
    k1 = b["K1"]
    for key in a.files:
        x, y = a[key], b[key]; ok = ~np.isnan(y[:, 0])
        print(f"{key}: rows {int(ok.sum())} max|cur - base| {float(np.abs(x[ok] - y[ok]).max()):.6g}   cur vs cur K=1 {float(np.abs(y[ok] - k1[ok]).max()):.6g}"
              f"   same argmax as base {int((x[ok].argmax(1) == y[ok].argmax(1)).sum())}/{int(ok.sum())}", flush=True)

@app.function(gpu="A10", volumes={"/w": VOL}, timeout=1800, cpu=8, memory=32768)
def a10(): run()
@app.function(gpu="T4", volumes={"/w": VOL}, timeout=1800, cpu=8, memory=32768)
def t4(): run()
@app.function(gpu="L4", volumes={"/w": VOL}, timeout=1800, cpu=8, memory=32768)
def l4(): run()

@app.local_entrypoint()
def main(which: str = "a10"):
    hs = [{"a10": a10, "t4": t4, "l4": l4}[w].spawn() for w in which.split(",")]
    for h in hs: h.get()

if __name__ == "__main__":
    run()

"""Verification-step lab: the time of a step of K = 1..8 tokens and of one MTP draft row, for engine variants run in child processes on
the same GPU (alternating), and optionally the per-kernel profile (TR_PROF) of chosen widths.

modal run bench/verify_lab.py --which t4 --variants "mma;dp4a=cur:TR_MMA=0" [--ks 1,2,4,8] [--prof 4] [--reps 2]
A variant is label[=build[:ENV=V,...]]; build "cur" is src/, "base" is BASE_SRC (an older engine.cu next to the current one).
On a rented machine: python -c "import sys; sys.path[:0] = ['bench/vast', 'bench']; import verify_lab; verify_lab.run('mma;dp4a=cur:TR_MMA=0')"
"""
import os, subprocess, sys
import modal
from modal_common import VOL, GGUF, image, ARCHS
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-engine-verifylab", image=_img)
W = f"/w/{GGUF}"
CHILD = r'''
import ctypes, os, sys, time
lib = ctypes.CDLL(sys.argv[1]); ks = [int(x) for x in sys.argv[2].split(",")]; prof = os.environ.get("TR_PROF")
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
D = ctypes.POINTER(ctypes.c_double)
lib.tr_step_split.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, D]
lib.tr_mtp_row_ms.restype = ctypes.c_double; lib.tr_mtp_row_ms.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.tr_prof_dump.argtypes = [ctypes.c_int]
e = lib.tr_load(b"@W@", 4096, 1)
o = (ctypes.c_double * 2)()
lib.tr_mtp_row_ms(e, 4)
if prof: lib.tr_prof_dump(4)
r = lib.tr_mtp_row_ms(e, 30)
if prof: sys.stderr.write("--- MTP row\n"); lib.tr_prof_dump(30)
else: print(f"MTP draft row: {r:.3f} ms", flush=True)
dm = getattr(lib, "tr_draft_ms", None)
if dm:
    dm.restype = ctypes.c_double; dm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    for Dd in (1, 3, 5, 7):
        r = dm(e, Dd, 1 if prof else 20)
        if prof: sys.stderr.write(f"--- GPU draft round D={Dd}\n"); lib.tr_prof_dump(Dd)
        else: print(f"GPU draft round D={Dd}: {r:.3f} ms ({r / Dd:.3f} per row)", flush=True)
for K in ks:
    pos = 200; tot = []; n = 8 if prof else 40
    for i in range(n + 6):
        lib.tr_step_split(e, (ctypes.c_int * K)(*[3000 + i * 7 + q for q in range(K)]), K, pos, o); pos += K
        if i == 5 and prof: lib.tr_prof_dump(6)
        if i >= 6: tot.append(o[1])
    if prof: sys.stderr.write(f"--- K={K}\n"); sys.stderr.flush(); lib.tr_prof_dump(n)
    else: tot.sort(); print(f"K={K}: step {sum(tot) / n:.3f} ms (median {tot[n // 2]:.3f})", flush=True)
'''.replace("@W@", W)

def build(src, out, arch, flags=""):
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} {flags} --use_fast_math -shared -Xcompiler -fPIC -o {out} {src}/engine.cu", shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); raise SystemExit("build " + src)

def run(variants="mma;dp4a=cur:TR_MMA=0", ks="1,2,3,4,5,6,7,8", prof="", reps=1, ptxas=False):
    g = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[g]
    vs, built = [], {}
    for v in variants.split(";"):
        label, _, spec = v.partition("=")
        src, _, envs = (spec or "cur").partition(":")
        if src not in built:
            built[src] = f"/tmp/vl_{src}.so"; build("/src_base" if src == "base" else "/src", built[src], arch)
        vs.append((label, built[src], dict(x.split("=", 1) for x in envs.split(",") if x)))
    if ptxas:
        r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -Xptxas -v -c -o /tmp/x.o /src/engine.cu", shell=True, capture_output=True, text=True)
        ls = r.stderr.splitlines()
        print("\n".join(" | ".join(x.strip() for x in ls[i:i + 4]) for i, l in enumerate(ls) if "Compiling entry" in l and ("mvm_mma" in l or "mvm_kernel" in l))[-6000:], flush=True)
    open("/tmp/vl_child.py", "w").write(CHILD)
    out = f"===== {g}\n"
    for rep in range(reps):
        for label, lib, env in vs:
            p = subprocess.run([sys.executable, "/tmp/vl_child.py", lib, ks], capture_output=True, text=True, env={**os.environ, **env})
            out += f"=== rep {rep} variant {label} {env}\n" + p.stdout + (p.stderr[-3000:] if p.returncode else "")
            if prof:
                p = subprocess.run([sys.executable, "/tmp/vl_child.py", lib, prof], capture_output=True, text=True, env={**os.environ, **env, "TR_PROF": "1", "TR_REP": os.environ.get("VL_REP", "8")})
                out += f"--- profile {label}\n" + p.stderr[-9000:]
            print(out, flush=True); out = ""

OPT = dict(volumes={"/w": VOL}, timeout=2400, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(**kw): run(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): run(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): run(**kw)

@app.local_entrypoint()
def main(which: str = "t4", variants: str = "mma;dp4a=cur:TR_MMA=0", ks: str = "1,2,3,4,5,6,7,8", prof: str = "", reps: int = 1, ptxas: bool = False):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(variants=variants, ks=ks, prof=prof, reps=reps, ptxas=ptxas) for w in which.split(",")]
    for h in hs: h.get()

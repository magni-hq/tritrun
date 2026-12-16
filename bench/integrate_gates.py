"""Gates and A/B of a merge, one container per card: each part runs in a process of its own (an engine loaded with ctypes keeps its
memory until the process ends, and two engines in one process disagree on 128-token wide steps).  Builds are cached by source and
flags (an nvcc shim), so the parts share them.  The output is also kept in the volume (/w/logs/<log>_<card>.txt).

  BASE_SRC=<dir with main's engine.cu, gguf.hpp> modal run --detach bench/integrate_gates.py --which t4,l4,a10 --log g3 \\
      --parts consistency,consistency_kv8,validate,spec,long,prefill,vram,load
On a rented machine (after bench/vast/setup.sh, main's source in /src_base):
  PYTHONPATH=bench/vast:bench python bench/integrate_gates.py --local --log g3 --parts ...
Part options: --spec-d 0,3,5 --reps 2 --longs 4096,16384,32000 --long-rounds 2 --vram-ctxs 4096,8192,32768 --env "A=1 B=2" (every part)
"""
import os, sys
import modal
from modal_common import VOL, image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = (image.pip_install("pyarrow").add_local_python_source("modal_common", "consistency", "validate", "validate_long", "spec_test", "mvm_steps", "prefill", "vram", "quality", "fork_long")
        .add_local_dir(os.path.join(ROOT, "src"), "/src"))
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-integrate-gates", image=_img)

L = "f = lambda fn: getattr(fn, 'local', fn); "
PARTS = {
    "consistency": L + "import consistency; f(consistency.run)('')",
    "consistency_kv8": L + "import consistency; f(consistency.run)('TR_KV8=1')",
    "validate": L + "import validate; f(validate.validate)()",
    "validate_long": L + "import validate_long; f(validate_long.run)()",
    "validate_long_base": L + "import os; os.environ['VL_SRC'] = '/src_base'; import validate_long; f(validate_long.run)()",
    "validate_long_kv8": L + "import os; os.environ['TR_KV8'] = '1'; import validate_long; f(validate_long.run)()",
    "validate_long_kv": L + "import validate_long; validate_long.run_kv()",
    "spec": "import spec_test; spec_test._body(drafts='{spec_d}', sets='orig,broad', variants='{spec_variants}', reps={reps})",
    "long": "import mvm_steps; mvm_steps.run({long_variants}, rounds={long_rounds}, longs='{longs}')",
    "fork_long": "import fork_long; fork_long.run('{longs}')",
    "steps": "import mvm_steps; mvm_steps.run(['base=base:', 'cur=src:'], rounds=3, ks='1,2,4,8')",
    "prefill": "import prefill; prefill.run(False, True, '512,2048', '0')",
    "vram": "import vram; vram.run('mem', '{vram_ctxs}', 1)",
    "abkv": "import vram; vram.run('abkv', '8192', {reps})",
    "lm": "import quality; quality.go('lm', 0)",
    "lmkv": "import quality; quality.go('lmkv', 0)",
    "load": "import load_time",
}

LOAD = r'''
import ctypes, json, os, subprocess, sys, time
# load time (tr_load, ctx 4096, MTP head on) of main and this source, alternating, each in a fresh process
from modal_common import ARCHS, GGUF
g = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
libs = {}
for n, s in (("base", "/src_base"), ("cur", "/src")):
    if os.path.exists(s + "/engine.cu"):
        subprocess.check_call(f"nvcc -O3 -std=c++17 -arch={ARCHS[g]} --use_fast_math -shared -Xcompiler -fPIC -o /tmp/load_{n}.so {s}/engine.cu", shell=True)
        libs[n] = f"/tmp/load_{n}.so"
child = "import ctypes, sys, time\nl = ctypes.CDLL(sys.argv[1]); l.tr_load.restype = ctypes.c_void_p; l.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]\n" \
        "t0 = time.time(); e = l.tr_load(sys.argv[2].encode(), 4096, int(sys.argv[3])); print('RES', time.time() - t0)\n"
open("/tmp/load_child.py", "w").write(child)
res = {}
for rep in range(4):
    for n in (list(libs) if rep % 2 == 0 else list(libs)[::-1]):
        for mtp in (0, 1):
            o = subprocess.run([sys.executable, "/tmp/load_child.py", libs[n], "/w/" + GGUF, str(mtp)], capture_output=True, text=True).stdout
            t = float([l for l in o.splitlines() if l.startswith("RES")][0].split()[1]); res.setdefault(f"{n} mtp={mtp}", []).append(t)
            print(f"[{g}] load rep {rep} {n} mtp={mtp} {t:.3f} s", flush=True)
for k, v in res.items(): print(f"[{g}] load median {k} {sorted(v)[len(v) // 2]:.3f} s (runs {', '.join(f'{x:.2f}' for x in v)})", flush=True)
'''

SHIM = r'''#!/usr/bin/env python3
# nvcc with a cache keyed by the arguments (without -o) and the source files' contents
import hashlib, os, shutil, subprocess, sys
a = sys.argv[1:]; out = a[a.index("-o") + 1] if "-o" in a else None
real = os.environ["REAL_NVCC"]
if not out: sys.exit(subprocess.call([real] + a))
h = hashlib.sha256(" ".join(x for i, x in enumerate(a) if not (i and a[i - 1] == "-o") and x != out).encode())
for x in a:
    if x.endswith(".cu") and os.path.exists(x):
        h.update(open(x, "rb").read())
        for f in sorted(os.listdir(os.path.dirname(x) or ".")):
            if f.endswith((".hpp", ".h", ".cuh")): h.update(open(os.path.join(os.path.dirname(x) or ".", f), "rb").read())
c = f"/tmp/nvcc_cache/{h.hexdigest()}"
if not os.path.exists(c):
    os.makedirs("/tmp/nvcc_cache", exist_ok=True)
    r = subprocess.call([real] + [c + ".part" if x == out else x for x in a])
    if r: sys.exit(r)
    os.replace(c + ".part", c)
shutil.copyfile(c, out)
'''

def setup_shim():
    import shutil
    if os.path.exists("/tmp/shim/nvcc"): return
    real = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    os.makedirs("/tmp/shim", exist_ok=True)
    open("/tmp/shim/nvcc", "w").write(SHIM); os.chmod("/tmp/shim/nvcc", 0o755)
    os.environ["REAL_NVCC"] = real; os.environ["PATH"] = "/tmp/shim:" + os.environ["PATH"]

def body(log, parts, spec_d="0,3,5", reps=2, longs="4096,16384,32000", long_rounds=2, vram_ctxs="4096,8192,32768", env="",
         spec_variants="cur;kv8=cur:TR_KV8=1;base=base", long_variants="['base=base:', 'cur=src:']", logdir="/w/logs"):
    import subprocess
    setup_shim()
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join("/tmp", "load_time.py"), "w").write(LOAD)
    penv = {**os.environ, **dict(x.split("=", 1) for x in env.split() if "=" in x)}
    penv["PYTHONPATH"] = os.pathsep.join(["/tmp"] + [os.path.abspath(x) for x in penv.get("PYTHONPATH", "").split(os.pathsep) if x] + [here])
    os.makedirs(logdir, exist_ok=True)
    with open(f"{logdir}/{log}", "a") as f:
        for part in parts.split(","):
            code = PARTS[part].format(spec_d=spec_d, reps=reps, longs=longs, long_rounds=long_rounds, vram_ctxs=vram_ctxs,
                                      spec_variants=spec_variants, long_variants=long_variants)
            f.write(f"######## {part} {env}\n"); f.flush(); print(f"######## {part} {env}", flush=True)
            p = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 cwd="/root" if os.path.isdir("/root") and os.environ.get("MODAL_TASK_ID") else here, env=penv)
            for line in p.stdout: f.write(line); f.flush(); print(line, end="", flush=True)
            p.wait(); f.write(f"######## {part} exit {p.returncode}\n"); f.flush()
            try: VOL.commit()
            except Exception: pass

OPT = dict(volumes={"/w": VOL}, timeout=6 * 3600, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(**kw): body(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): body(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): body(**kw)

@app.local_entrypoint()
def main(which: str = "t4,l4,a10", log: str = "gates", parts: str = "consistency,validate,spec,long", spec_d: str = "0,3,5", reps: int = 2,
         longs: str = "4096,16384,32000", long_rounds: int = 2, vram_ctxs: str = "4096,8192,32768", env: str = "",
         spec_variants: str = "cur;kv8=cur:TR_KV8=1;base=base", long_variants: str = "['base=base:', 'cur=src:']"):
    kw = dict(parts=parts, spec_d=spec_d, reps=reps, longs=longs, long_rounds=long_rounds, vram_ctxs=vram_ctxs, env=env,
              spec_variants=spec_variants, long_variants=long_variants)
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(log=f"{log}_{w}.txt", **kw) for w in which.split(",")]
    for h in hs: h.get()

if __name__ == "__main__" and "--local" in sys.argv:
    a = sys.argv[1:]
    opt = lambda k, d: next((a[i + 1] for i, x in enumerate(a) if x == f"--{k}"), d)
    body(log=opt("log", "gates") + "_local.txt", parts=opt("parts", "consistency"), spec_d=opt("spec-d", "0,3,5"), reps=int(opt("reps", 2)),
         longs=opt("longs", "4096,16384,32000"), long_rounds=int(opt("long-rounds", 2)), vram_ctxs=opt("vram-ctxs", "4096,8192,32768"),
         env=opt("env", ""), spec_variants=opt("spec-variants", "cur;kv8=cur:TR_KV8=1;base=base"),
         long_variants=opt("long-variants", "['base=base:', 'cur=src:']"), logdir=opt("logdir", "/w/logs"))

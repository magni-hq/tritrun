"""Narrow matmul lab (bench/mvm_lab.cu): per-shape kernel times with the L2 cold, against a streaming read of the same bytes, and
bit-exactness of every variant against main's kernel.

Modal:  modal run bench/mvm_lab.py --which t4,a10 --args "K=1,2"          (at most two cards at a time)
local:  PYTHONPATH=bench/vast:bench python bench/mvm_lab.py "K=1,2" ...   (a machine with nvcc and /src -> this repo's src)
"""
import os, subprocess, sys
import modal
from modal_common import image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
app = modal.App("bonsai25-mvm-lab", image=image.add_local_python_source("modal_common")
                .add_local_dir(os.path.join(ROOT, "src"), "/src").add_local_file(os.path.join(ROOT, "bench", "mvm_lab.cu"), "/lab/mvm_lab.cu"))

def run(args="", defs=""):
    g = subprocess.check_output("nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[g.split(",")[0].strip()]
    lab = "/lab/mvm_lab.cu" if os.path.exists("/lab/mvm_lab.cu") else os.path.join(ROOT, "bench", "mvm_lab.cu")
    out = f"===== {g} {defs}\n"
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -I/src {defs} -o /tmp/mvm_lab {lab}", shell=True, capture_output=True, text=True)
    if r.returncode: print(out + "BUILD FAILED\n" + r.stderr[-4000:], flush=True); return
    p = subprocess.run(f"/tmp/mvm_lab {args}", shell=True, capture_output=True, text=True)
    print(out + p.stdout + p.stderr[-3000:], flush=True)

OPT = dict(timeout=2400, cpu=4, memory=8192)
@app.function(gpu="T4", **OPT)
def t4(args, defs): run(args, defs)
@app.function(gpu="L4", **OPT)
def l4(args, defs): run(args, defs)
@app.function(gpu="A10", **OPT)
def a10(args, defs): run(args, defs)

@app.local_entrypoint()
def main(which: str = "t4", args: str = "", defs: str = ""):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(args, defs) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:400])

if __name__ == "__main__":
    a = sys.argv[1:]
    defs = " ".join(x for x in a if x.startswith("-D"))
    run(" ".join(x for x in a if not x.startswith("-D")), defs)

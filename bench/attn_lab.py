"""Attention lab (bench/attn_lab.cu): narrow-step split attention and wide attention on random KV caches, against a streaming read,
with accuracy and narrow-invariance checks.

Modal:  modal run bench/attn_lab.py --which t4,a10 --args "L=4096,32000 K=1,4 variants=v1:TR_ATTN=1+TR_WATTN=1/v2:"
local:  python bench/attn_lab.py L=32000 ...       (a machine with nvcc; src = this repo's src)
"""
import os, subprocess, sys
import modal
from modal_common import image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
app = modal.App("bonsai25-attn-lab", image=image.add_local_python_source("modal_common")
                .add_local_dir(os.path.join(ROOT, "src"), "/src").add_local_file(os.path.join(ROOT, "bench", "attn_lab.cu"), "/lab/attn_lab.cu"))

def run(args="", defs=""):
    g = subprocess.check_output("nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[g.split(",")[0].strip()]
    lab = "/lab/attn_lab.cu" if os.path.exists("/lab/attn_lab.cu") else os.path.join(ROOT, "bench", "attn_lab.cu")
    inc = "/src" if os.path.exists("/src/engine.cu") else os.path.join(ROOT, "src")
    out = f"===== {g} {defs}\n"
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -I{inc} {defs} -o /tmp/attn_lab {lab}", shell=True, capture_output=True, text=True)
    if r.returncode: print(out + "BUILD FAILED\n" + r.stderr[-4000:], flush=True); return
    pre = "compute-sanitizer --print-limit 5 " if args.startswith("san ") else ""
    if pre: args = args[4:]
    p = subprocess.run(f"{pre}/tmp/attn_lab {args}", shell=True, capture_output=True, text=True)
    print(out + p.stdout + p.stderr[-3000:] + f"\n[exit {p.returncode}]", flush=True)

OPT = dict(timeout=2400, cpu=4, memory=16384)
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

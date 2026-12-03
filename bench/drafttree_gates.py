"""Gates and A/B of a change in one container per card: consistency, validate (24 greedy tokens vs the fork), spec_test (this source vs
BASE_SRC, every output compared with plain greedy), long-context MTP (mvm_steps --longs).  The output is also kept in the volume
(/w/logs/<log>_<card>.txt), so a detached run survives the client.

BASE_SRC=<dir with main's engine.cu, gguf.hpp> modal run --detach bench/drafttree_gates.py --which t4,l4,a10 --log gates
"""
import os, sys
import modal
from modal_common import VOL, image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = (image.add_local_python_source("modal_common", "consistency", "validate", "spec_test", "mvm_steps")
        .add_local_dir(os.path.join(ROOT, "src"), "/src"))
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-drafttree-gates", image=_img)

# each part in a process of its own (an engine loaded with ctypes keeps its memory until the process ends)
PARTS = {"consistency": "import consistency; consistency.run.local('')",
         "validate": "import validate; validate.validate.local()",
         "spec": "import spec_test; spec_test._body(drafts='{spec_d}', sets='orig,broad', variants='cur;base=base', reps={reps})",
         "long": "import mvm_steps; mvm_steps.run(['base=base:', 'cur=src:'], rounds={long_rounds}, longs='{longs}')"}

def body(log, parts, spec_d, reps, longs, long_rounds):
    import subprocess
    os.makedirs("/w/logs", exist_ok=True)
    with open(f"/w/logs/{log}", "w") as f:
        for part in parts.split(","):
            code = PARTS[part].format(spec_d=spec_d, reps=reps, longs=longs, long_rounds=long_rounds)
            f.write(f"######## {part}\n"); f.flush(); print(f"######## {part}", flush=True)
            p = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/root")
            for line in p.stdout: f.write(line); f.flush(); print(line, end="", flush=True)
            p.wait(); f.write(f"######## {part} exit {p.returncode}\n"); f.flush()
            VOL.commit()

OPT = dict(volumes={"/w": VOL}, timeout=3 * 3600, cpu=4, memory=24576)
@app.function(gpu="T4", **OPT)
def t4(**kw): body(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): body(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): body(**kw)

@app.local_entrypoint()
def main(which: str = "t4,l4,a10", log: str = "gates", parts: str = "consistency,validate,spec,long", spec_d: str = "0,3", reps: int = 2,
         longs: str = "4096,16384,32000", long_rounds: int = 1):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(log=f"{log}_{w}.txt", parts=parts, spec_d=spec_d, reps=reps, longs=longs, long_rounds=long_rounds)
          for w in which.split(",")]
    for h in hs: h.get()

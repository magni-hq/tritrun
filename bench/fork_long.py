"""The PrismML fork at long context: llama-bench token generation (64 tokens) after a context of L tokens (-d), with F16 and q8_0 K/V
caches (flash attention on), plus the GPU's peak used memory while each configuration runs (sampled with nvidia-smi).

Modal:  modal run bench/fork_long.py --which t4,l4,a10 [--depths 4096,16384,32000]
local:  PYTHONPATH=bench/vast:bench python bench/fork_long.py 4096,16384,32000,65536
"""
import os, subprocess, sys, threading, time
import modal
from modal_common import VOL, image
app = modal.App("bonsai25-fork-long", image=image.add_local_python_source("modal_common"))
WP = "/w/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"

def run(depths="4096,16384,32000"):
    g = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    exe = subprocess.check_output("find /opt/prism -name llama-bench -type f | head -1", shell=True, text=True).strip()
    env = {**os.environ, "LD_LIBRARY_PATH": os.path.dirname(exe)}
    print(f"===== {g}", flush=True)
    for kv in ("f16", "q8_0"):
        for d in depths.split(","):
            peak = [0]; stop = [False]
            def sample():
                while not stop[0]:
                    try: peak[0] = max(peak[0], int(subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, text=True).split()[0]))
                    except Exception: pass
                    time.sleep(0.2)
            th = threading.Thread(target=sample); th.start()
            r = subprocess.run(f"{exe} -m {WP} -ngl 99 -fa 1 -ctk {kv} -ctv {kv} -p 0 -n 64 -d {d} -r 2 -o csv", shell=True, capture_output=True, text=True, env=env)
            stop[0] = True; th.join()
            rows = [l for l in r.stdout.splitlines() if l and not l.startswith("build_commit")]
            ts = [l.split(",") for l in rows]
            tg = [x for x in ts if len(x) > 5]
            avg = tg[-1][-2].strip('"') if tg else "?"
            print(f"fork KV {kv:5s} depth {d:>6s}: tg64 {avg} tok/s  peak VRAM {peak[0]} MiB" + ("" if tg else "  FAILED " + (r.stderr[-800:])), flush=True)

OPT = dict(volumes={"/w": VOL}, timeout=3600, cpu=4, memory=16384)
@app.function(gpu="T4", **OPT)
def t4(depths): run(depths)
@app.function(gpu="L4", **OPT)
def l4(depths): run(depths)
@app.function(gpu="A10", **OPT)
def a10(depths): run(depths)

@app.local_entrypoint()
def main(which: str = "t4,l4,a10", depths: str = "4096,16384,32000"):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(depths) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:400])

if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "4096,16384,32000")

"""Where plain decode (K=1) loses against the DRAM read ceiling.

bw:    bench/bw_lab.cu on the card: streaming-read ceiling, and the K=1 step's matrix sequence as pure read kernels in a CUDA graph
       (alone and with tiny dependent kernels between matrices: the cost of a kernel boundary on this card)
nsys:  nsys trace of graph-replayed K=1 steps of the engine (one or more builds), per-kernel-class breakdown of one step:
       count, duration, critical-path share (end minus the previous kernel's end), idle gaps, bytes and GB/s of the matmuls

modal run bench/decodebw.py --which a10 --mode bw
BASE_SRC=<main's src> modal run bench/decodebw.py --which a10,t4 --mode nsys --variants "base=base:;cur=src:"
local (rented machine, after bench/vast/setup.sh + nsys on PATH):  PYTHONPATH=bench/vast:bench python bench/decodebw.py nsys "cur=src:"
"""
import collections, csv, os, subprocess, sys
import modal
from modal_common import VOL, GGUF, image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = (image.run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-systems-12-4 > /dev/null || true",
                           "find / -name nsys -type f 2>/dev/null | head -3")
        .add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
        .add_local_file(os.path.join(ROOT, "bench", "bw_lab.cu"), "/bench/bw_lab.cu"))
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-decodebw", image=_img)
W = f"/w/{GGUF}"
CHILD = r'''
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
D = ctypes.POINTER(ctypes.c_double)
lib.tr_step_split.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, D]
e = lib.tr_load(sys.argv[2].encode(), 4096, 0)
o = (ctypes.c_double * 2)(); pos = 200; tot = []
for i in range(int(sys.argv[3]) + 10):
    lib.tr_step_split(e, (ctypes.c_int * 1)(3000 + i * 7), 1, pos, o); pos += 1
    if i >= 10: tot.append(o[1])
tot.sort(); print("STEP median %.4f ms" % tot[len(tot) // 2], flush=True)
'''

def mbytes(rows, cols): return ((rows + 1023) // 1024) * 1024 * (cols // 128) * 28

def mat_of(i):
    """i-th matmul of a K=1 step -> (label, bytes)"""
    if i >= 256: return "head", mbytes(248320, 5120)
    l, m = divmod(i, 4); at = (l + 1) % 4 == 0
    if m == 0: return ("A.attn", mbytes(14336, 5120)) if at else ("A.gdn", mbytes(16384, 5120))
    return {1: ("B", mbytes(5120, 6144)), 2: ("C", mbytes(34816, 5120)), 3: ("D", mbytes(5120, 17408))}[m]

def short(n):
    n = n.replace("void ", "")
    return n.split("<")[0].split("(")[0].strip() or n[:30]

def analyse(csvf, label):
    rows = list(csv.DictReader(open(csvf)))
    if not rows: return f"{label}: empty trace\n"
    k = {c.lower(): c for c in rows[0]}
    col = lambda *names: next(k[c] for c in k if all(x in c for x in names))
    cS, cD, cN = col("start"), col("duration"), col("name")
    cGX, cGY = col("grdx"), col("grdy")
    ev = sorted(({"s": float(r[cS]), "d": float(r[cD]), "n": short(r[cN]), "g": f"{r[cGX]}x{r[cGY]}"} for r in rows), key=lambda e: e["s"])
    steps, cur = [], None                                       # a step starts at its first memset (ssq) before embed_kernel
    for i, e in enumerate(ev):
        if e["n"] == "embed_kernel":
            st = [x for x in (ev[i - 1:i] if i else []) if "memset" in x["n"].lower()]
            cur = st + [e]; steps.append(cur)
        elif cur is not None: cur.append(e)
    steps = steps[-15:]
    out = f"=== {label}: {len(steps)} steps analysed (last of the trace)\n"
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0, ""])   # count, duration, critical, gap-before, bytes, grid
    side = collections.defaultdict(lambda: [0, 0.0])
    tsteps = []
    for s in steps:
        main = [e for e in s if e["n"] != "l2pf_kernel"]
        for e in s:
            if e["n"] == "l2pf_kernel": side["l2pf_kernel"][0] += 1; side["l2pf_kernel"][1] += e["d"]
        t0 = main[0]["s"]; pend = t0; mi = 0; last = "start"
        for e in main:
            n = e["n"]
            if n.startswith("mvm_"):
                key, b = mat_of(mi); mi += 1; last = key.split(".")[0]
            else:
                key, b = f"{n} after {last}", 0
            end = e["s"] + e["d"]
            a = agg[key]; a[0] += 1; a[1] += e["d"]; a[2] += max(0.0, end - pend); a[3] += e["s"] - pend; a[4] += b; a[5] = e["g"]
            pend = max(pend, end)
        tsteps.append(pend - t0)
    ns = len(steps)
    T = sorted(tsteps)[ns // 2]
    out += f"step (first kernel start to last end, median): {T / 1e3:.1f} us; matmuls in a step: {mi}\n"
    out += f"{'class':34s} {'n/step':>6s} {'dur us':>8s} {'crit us/step':>12s} {'share':>6s} {'gap us':>7s} {'GB/s dur':>9s} {'GB/s crit':>9s}  grid\n"
    tot_c = 0.0
    for key, (c, d, cr, g, b, grid) in sorted(agg.items(), key=lambda kv: -kv[1][2]):
        tot_c += cr
        bw = f"{b / d:9.1f} {b / cr:9.1f}" if b else " " * 19
        out += f"{key:34s} {c / ns:6.1f} {d / c / 1e3:8.2f} {cr / ns / 1e3:12.1f} {cr / ns / T * 100:5.1f}% {g / c / 1e3:7.2f} {bw}  {grid}\n"
    mm = [v for kk, v in agg.items() if kk in ("A.gdn", "A.attn", "B", "C", "D", "head")]
    mb_ = sum(v[4] for v in mm) / ns; md = max(1e-9, sum(v[1] for v in mm) / ns); mc = sum(v[2] for v in mm) / ns
    out += (f"matmuls: {mb_ / 1e9:.3f} GB/step, duration {md / 1e3:.1f} us ({mb_ / md:.1f} GB/s while running), critical {mc / 1e3:.1f} us; "
            f"other kernels critical {(sum(v[2] for v in agg.values()) / ns - mc) / 1e3:.1f} us; idle gaps {sum(max(0, v[3]) for v in agg.values()) / ns / 1e3:.1f} us\n")
    for kk, (c, d) in side.items(): out += f"side stream {kk}: {c / ns:.1f}/step, {d / c / 1e3:.2f} us each\n"
    return out

def find_nsys():
    return subprocess.run("which nsys || find / -name nsys -type f -path '*bin*' 2>/dev/null | head -1", shell=True, capture_output=True, text=True).stdout.split()[0]

def run(mode, variants, steps=20):
    g = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[g]
    out = f"===== {g}\n"
    if mode == "bw":
        r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} -o /tmp/bw_lab /bench/bw_lab.cu && /tmp/bw_lab", shell=True, capture_output=True, text=True)
        print(out + r.stdout + r.stderr[-2000:], flush=True); return
    nsys = find_nsys()
    open("/tmp/child.py", "w").write(CHILD)
    vs = []
    for v in variants:
        name, rest = v.split("=", 1); src, flags = rest.split(":", 1)
        src = {"src": "/src", "base": "/src_base"}.get(src, src)
        nv = " ".join(f for f in flags.split() if f.startswith("-"))
        env = {**os.environ, **dict(f.split("=", 1) for f in flags.split() if not f.startswith("-") and "=" in f)}
        vs.append((name, f"/tmp/{name}.so", subprocess.Popen(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math {nv} -shared -Xcompiler -fPIC -o /tmp/{name}.so {src}/engine.cu",
                                                             shell=True, stderr=subprocess.PIPE, text=True), env))
    for name, so, b, env in vs:
        err = b.communicate()[1]
        if b.returncode: out += f"build failed {name}: {err[-1500:]}\n"; continue
        p = subprocess.run([sys.executable, "/tmp/child.py", so, W, "60"], capture_output=True, text=True, env=env)
        out += f"{name}: without profiler {p.stdout.strip()} {p.stderr[-500:] if p.returncode else ''}\n"
        rep = f"/tmp/{name}"
        p = subprocess.run(f"{nsys} profile -t cuda --cuda-graph-trace=node -o {rep} -f true {sys.executable} /tmp/child.py {so} {W} {steps}",
                           shell=True, capture_output=True, text=True, env=env)
        out += f"{name}: under nsys {[l for l in p.stdout.splitlines() if 'STEP' in l]}\n"
        if p.returncode: out += p.stdout[-1500:] + p.stderr[-1500:]; continue
        subprocess.run(f"{nsys} stats -r cuda_gpu_trace -f csv -o {rep} {rep}.nsys-rep", shell=True, capture_output=True, text=True)
        cs = [f for f in os.listdir("/tmp") if f.startswith(name + "_cuda_gpu_trace") and f.endswith(".csv")]
        if not cs: out += "no trace csv\n"; continue
        out += analyse("/tmp/" + cs[0], f"{name} [{g}]")
        print(out, flush=True); out = ""
    print(out, flush=True)

OPT = dict(volumes={"/w": VOL}, timeout=2400, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(mode, variants): run(mode, variants)
@app.function(gpu="L4", **OPT)
def l4(mode, variants): run(mode, variants)
@app.function(gpu="A10", **OPT)
def a10(mode, variants): run(mode, variants)

@app.local_entrypoint()
def main(which: str = "a10", mode: str = "bw", variants: str = "cur=src:"):
    v = [x for x in variants.split(";") if x]
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(mode, v) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:400])

if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1:])

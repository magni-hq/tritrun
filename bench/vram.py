"""Device memory: per-buffer breakdown of tritrun (TR_MEMLOG tags via tr_mem_report), peak VRAM (nvidia-smi, polled) of tritrun and the
fork at the same context, and a speed A/B against an older src/ (BASE_SRC), all in one container.

  modal run bench/vram.py --what mem --ctxs 8192,32768          # breakdown + peaks, ours / base / fork
  modal run bench/vram.py --what speed                          # plain + MTP decode, prefill 2048: ours vs base, alternating
  modal run bench/vram.py --what low --ctxs 4096                # TR_LOWVRAM=1 vs default: peak and speed
"""
import json, os, subprocess, sys, time, threading
import modal
from modal_common import VOL, GGUF, image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-engine-vram", image=_img)
W = f"/w/{GGUF}"
WP = "/w/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
PROMPTS = ["Implement quicksort in Python and explain its complexity.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "A train leaves at 3pm travelling 60 mph; another leaves at 4pm at 80 mph on the same track. When does the second catch the first? Show your work.",
           "Summarise the main causes of the French Revolution in five bullet points."]

CHILD = r'''
import ctypes, json, os, sys, time
d = json.load(open("/tmp/toks.json")); mtp = int(sys.argv[1]); ctx = int(sys.argv[2]); what = sys.argv[3]
lib = ctypes.CDLL(os.environ["TR_LIB"])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
rep = getattr(lib, "tr_mem_report", None)
if rep: rep.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
if os.environ.get("FIT_MIB"):          # emulate a card with FIT_MIB of device memory: hold the rest (this process's context counts too)
    import glob
    rt = ctypes.CDLL(sorted(glob.glob("/usr/local/cuda/lib64/libcudart.so.12*"))[0])
    fr, to = ctypes.c_size_t(), ctypes.c_size_t(); rt.cudaMemGetInfo(ctypes.byref(fr), ctypes.byref(to))
    hold = to.value - int(os.environ["FIT_MIB"]) * 2**20; ptr = ctypes.c_void_p()
    assert rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(hold)) == 0
    rt.cudaMemGetInfo(ctypes.byref(fr), ctypes.byref(to)); print("FIT held MiB", hold >> 20, "free MiB", fr.value >> 20, flush=True)
e = lib.tr_load(b"@W@", ctx, mtp)
if rep: rep(e, b"load")
D = 3 if mtp else 0
def gen(t, nn):
    arr = (ctypes.c_int * len(t))(*t); out = (ctypes.c_int * (nn + 8))(); st = (ctypes.c_double * 5)()
    t0 = time.time(); m = lib.tr_generate(e, arr, len(t), nn, None, 0, D, out, st); tt = time.time() - t0
    return m, tt, st, list(out[:m])
res = {}
# prefill of the long prompt (best of 3, first token only)
best = 1e9
for r in range(3):
    m, tt, st, o = gen(d["long"], 1); best = min(best, tt)
res["prefill_tps"] = len(d["long"]) / best
# decode on the short prompts
n = 0; dec = 0.0; ac = dr = rn = 0.0; outs = []
for t in d["short"]:
    m, tt, st, o = gen(t, 200); n += m - 1; dec += st[4]; rn += st[0]; ac += st[1]; dr += st[2]; outs.append(o[:16])
res["decode_tps"] = n / dec; res["tok_per_round"] = 1 + ac / max(1, rn); res["first16"] = outs
# long prompt then decode (fills the context further: KV, graphs at a long position)
m, tt, st, o = gen(d["long"], 64)
if rep: rep(e, b"after_gen")
print("RES", json.dumps(res), flush=True)
'''.replace("@W@", W)

GROW = r'''
import ctypes, json, os, sys
allt = json.load(open("/tmp/alltoks.json")); mtp = int(sys.argv[1])
lib = ctypes.CDLL(os.environ["TR_LIB"])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
e = lib.tr_load(b"@W@", 16384, mtp)
res = []
for n, nn in ((3990, 200), (4100, 64), (8300, 64), (100, 64)):   # decode across 4096; prefill across 4096 and 8192; back to short
    t = allt[:n]; arr = (ctypes.c_int * n)(*t); out = (ctypes.c_int * (nn + 8))(); st = (ctypes.c_double * 5)()
    m = lib.tr_generate(e, arr, n, nn, None, 0, 3 if mtp else 0, out, st); res.append(list(out[:m]))
print("RES", json.dumps(res), flush=True)
'''.replace("@W@", W)


class Vram:
    def __init__(self, dt=0.1):
        self.peak = 0; self.stop = False; self.dt = dt; self.t = threading.Thread(target=self.loop, daemon=True); self.t.start()
    def loop(self):
        while not self.stop:
            try: self.peak = max(self.peak, int(subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True).split()[0]))
            except Exception: pass
            time.sleep(self.dt)
    def done(self): self.stop = True; self.t.join(); return self.peak


def setup():
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    libs = {}
    for name, src in [("ours", "/src/engine.cu"), ("base", "/src_base/engine.cu")]:
        if not os.path.exists(src): continue
        r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={ARCHS[gname]} --use_fast_math -shared -Xcompiler -fPIC -o /tmp/{name}.so {src}", shell=True, capture_output=True, text=True)
        if r.returncode: print(r.stderr[-3000:]); raise SystemExit("build " + name)
        libs[name] = f"/tmp/{name}.so"
        ru = subprocess.run(f"cuobjdump -res-usage /tmp/{name}.so | grep -o 'STACK:[0-9]*\\|LOCAL:[0-9]*' | sort -u | sort -t: -k2 -n | tail -3", shell=True, capture_output=True, text=True).stdout
        print(f"{name} kernel stack/local bytes (count value):", " | ".join(ru.split("\n")), flush=True)
    ls = subprocess.check_output("find /opt/prism -name llama-server -type f | head -1", shell=True, text=True).strip()
    env = {**os.environ, "LD_LIBRARY_PATH": os.path.dirname(ls)}
    import glob
    text = ""
    for f in sorted(glob.glob("/usr/share/common-licenses/*")):
        try: text += open(f, encoding="utf8", errors="replace").read()
        except Exception: pass
        if len(text) > 60000: break
    open("/tmp/text.txt", "w").write(text[:60000])
    lt = os.path.join(os.path.dirname(ls), "llama-tokenize")
    o = subprocess.run(f"{lt} -m {W} -f /tmp/text.txt --ids --no-bos 2>/dev/null", shell=True, capture_output=True, text=True, env=env).stdout
    allt = json.loads(o.strip().splitlines()[-1]); long_ = allt[:2048]
    json.dump(allt, open("/tmp/alltoks.json", "w"))
    short = []
    for q in PROMPTS:
        o = subprocess.run(f"{lt} -m {W} -p {json.dumps(q)} --ids 2>/dev/null", shell=True, capture_output=True, text=True, env=env).stdout
        short.append(json.loads(o.strip().splitlines()[-1]))
    json.dump({"long": long_, "short": short}, open("/tmp/toks.json", "w"))
    open("/tmp/child.py", "w").write(CHILD)
    print("GPU", gname, "long prompt", len(long_), flush=True)
    return gname, libs, ls, env


def ours(lib, mtp, ctx, extra_env=None):
    v = Vram()
    o = subprocess.run([sys.executable, "/tmp/child.py", str(mtp), str(ctx), "x"], capture_output=True, text=True, env={**os.environ, "TR_LIB": lib, **(extra_env or {})})
    pk = v.done()
    line = [l for l in o.stdout.splitlines() if l.startswith("RES")]
    if not line: print(o.stdout[-1500:], o.stderr[-3000:]); return None
    r = json.loads(line[0][4:]); r["peak_mib"] = pk
    r["fit"] = [l for l in o.stdout.splitlines() if l.startswith("FIT")]
    r["mem"] = [l for l in o.stderr.splitlines() if l.startswith("MEM ")]
    return r


def fork(ls, env, mtp, ctx):
    import requests
    d = json.load(open("/tmp/toks.json"))
    extra = "--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0" if mtp else ""
    v = Vram()
    p = subprocess.Popen(f"{ls} -m {W if mtp else WP} -ngl 99 -fa on -c {ctx} -np 1 --port 8099 --cache-ram 0 {extra} > /tmp/s.log 2>&1", shell=True, env=env)
    for _ in range(900):
        try:
            if requests.get("http://127.0.0.1:8099/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(0.5)
    n = t = 0.0
    r = requests.post("http://127.0.0.1:8099/completion", json={"prompt": d["long"], "n_predict": 64, "temperature": 0, "ignore_eos": True, "cache_prompt": False}, timeout=1800).json()
    pre = r["timings"]["prompt_per_second"]
    for tk in d["short"]:
        r = requests.post("http://127.0.0.1:8099/completion", json={"prompt": tk, "n_predict": 200, "temperature": 0, "ignore_eos": True, "cache_prompt": False}, timeout=900).json()
        n += r["timings"]["predicted_n"]; t += r["timings"]["predicted_ms"] / 1e3
    subprocess.run("pkill -9 llama-server", shell=True); p.wait(); time.sleep(3)
    pk = v.done()
    bufs = [l.strip() for l in open("/tmp/s.log", errors="replace") if "MiB" in l and "http" not in l]
    return {"decode_tps": n / t, "prefill_tps": pre, "peak_mib": pk, "bufs": bufs}


def run(what="mem", ctxs="8192,32768", reps=3):
    gname, libs, ls, env = setup()
    C = [int(x) for x in ctxs.split(",")]
    if what == "mem":
        for ctx in C:
            for mtp in (0, 1):
                for name, lib in libs.items():
                    r = ours(lib, mtp, ctx)
                    if r is None: print(f"[{gname}] ctx={ctx} mtp={mtp} {name} FAILED", flush=True); continue
                    for l in r.pop("mem"): print(f"[{gname}] ctx={ctx} mtp={mtp} {name} {l}", flush=True)
                    print(f"[{gname}] ctx={ctx} mtp={mtp} {name} {json.dumps(r)}", flush=True)
                r = fork(ls, env, mtp, ctx)
                for l in r.pop("bufs"): print(f"[{gname}] ctx={ctx} mtp={mtp} fork | {l}", flush=True)
                print(f"[{gname}] ctx={ctx} mtp={mtp} fork {json.dumps(r)}", flush=True)
    elif what == "speed":
        res = {}
        for rep in range(reps):
            for mtp in (0, 1):
                for name, lib in (libs.items() if rep % 2 == 0 else reversed(list(libs.items()))):
                    r = ours(lib, mtp, C[0]); r.pop("mem")
                    res.setdefault(f"{name}_mtp{mtp}", []).append(r)
                    print(f"[{gname}] rep{rep} {name} mtp={mtp} ctx={C[0]} {json.dumps(r)}", flush=True)
        med = lambda xs: sorted(xs)[len(xs) // 2]
        summ = {k: {m: round(med([x[m] for x in v]), 2) for m in ("decode_tps", "prefill_tps", "tok_per_round", "peak_mib")} for k, v in res.items()}
        print(f"[{gname}] SUMMARY", json.dumps(summ), flush=True)
        for mtp in (0, 1):
            a, b = summ.get(f"ours_mtp{mtp}"), summ.get(f"base_mtp{mtp}")
            if a and b: print(f"[{gname}] mtp={mtp} ours/base decode {a['decode_tps'] / b['decode_tps']:.4f} prefill {a['prefill_tps'] / b['prefill_tps']:.4f} peak {a['peak_mib']} vs {b['peak_mib']}", flush=True)
    elif what in ("ab", "abkv"):                                       # plain prefill + decode: ours with its cuts undone one by one, vs base
        vs = [("ours", "ours", {}), ("kvfull", "ours", {"TR_KV_FULL": "1"}), ("lead", "ours", {"TR_KV_LEAD": "1000000"})] if what == "abkv" else              [("ours", "ours", {}), ("kvfull", "ours", {"TR_KV_FULL": "1"}), ("kvfull_stack1k", "ours", {"TR_KV_FULL": "1", "TR_STACK": "1024"}), ("base", "base", {})]
        res = {}
        for rep in range(reps):
            for name, lib, ev in (vs if rep % 2 == 0 else vs[::-1]):
                r = ours(libs[lib], 0, C[0], ev); r.pop("mem"); r.pop("first16")
                res.setdefault(name, []).append(r)
                print(f"[{gname}] ab rep{rep} {name} {json.dumps(r)}", flush=True)
        med = lambda xs: sorted(xs)[len(xs) // 2]
        print(f"[{gname}] AB", json.dumps({k: {m: round(med([x[m] for x in v]), 2) for m in ("decode_tps", "prefill_tps", "peak_mib")} for k, v in res.items()}), flush=True)
    elif what == "probe":                                    # what grows device memory after load: graphs, stack limit
        for mtp in (0, 1):
            for ev in ({}, {"TR_NOGRAPH": "1"}, {"TR_STACK": "256"}):
                r = ours(libs["ours"], mtp, C[0], ev)
                if r is None: print(f"[{gname}] probe {ev} mtp={mtp} FAILED", flush=True); continue
                for l in r.pop("mem"):
                    if "used_MiB" in l or "info:" in l: print(f"[{gname}] probe {ev} mtp={mtp} {l}", flush=True)
                r.pop("first16"); print(f"[{gname}] probe {ev} mtp={mtp} {json.dumps(r)}", flush=True)
    elif what == "grow":                                     # KV growth across granules: tokens equal to whole-buffer allocation
        open("/tmp/grow.py", "w").write(GROW)
        for mtp in (0, 1):
            outs = {}
            for ev in ({"TR_KV_FULL": "1"}, {}):
                v = Vram()
                o = subprocess.run([sys.executable, "/tmp/grow.py", str(mtp)], capture_output=True, text=True, env={**os.environ, "TR_LIB": libs["ours"], **ev})
                pk = v.done()
                line = [l for l in o.stdout.splitlines() if l.startswith("RES")]
                if not line: print(o.stdout[-1500:], o.stderr[-3000:]); continue
                outs[bool(ev)] = json.loads(line[0][4:])
                print(f"[{gname}] grow mtp={mtp} {ev} peak_mib={pk} lens={[len(x) for x in outs[bool(ev)]]}", flush=True)
            if len(outs) == 2: print(f"[{gname}] grow mtp={mtp} lazy == full: {outs[True] == outs[False]}", flush=True)
    elif what == "low":
        for ctx in C:
            for mtp in (0, 1):
                for lowenv in ({}, {"TR_LOWVRAM": "1"}, {"FIT_MIB": "6144"}, {"TR_LOWVRAM": "1", "FIT_MIB": "6144"}):
                    r = ours(libs["ours"], mtp, ctx, lowenv)
                    if r is None: print(f"[{gname}] low ctx={ctx} mtp={mtp} {lowenv} FAILED", flush=True); continue
                    for l in r.pop("mem"): print(f"[{gname}] {lowenv} ctx={ctx} mtp={mtp} {l}", flush=True)
                    print(f"[{gname}] {lowenv} ctx={ctx} mtp={mtp} {json.dumps(r)}", flush=True)


@app.function(gpu="T4", volumes={"/w": VOL}, timeout=5400, cpu=8, memory=24576)
def t4(what: str, ctxs: str, reps: int): run(what, ctxs, reps)
@app.function(gpu="L4", volumes={"/w": VOL}, timeout=5400, cpu=8, memory=24576)
def l4(what: str, ctxs: str, reps: int): run(what, ctxs, reps)
@app.function(gpu="A10", volumes={"/w": VOL}, timeout=5400, cpu=8, memory=24576)
def a10(what: str, ctxs: str, reps: int): run(what, ctxs, reps)


@app.local_entrypoint()
def main(what: str = "mem", ctxs: str = "8192,32768", gpu: str = "t4", reps: int = 3):
    {"t4": t4, "l4": l4, "a10": a10}[gpu].remote(what, ctxs, reps)

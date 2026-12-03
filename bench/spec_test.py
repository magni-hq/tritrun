"""Speculative (MTP) vs plain greedy decode on one GPU: identical outputs, acceptance, tokens per round, tok/s.

Variants run in child processes on the same GPU, alternating, so they can be compared with each other:
  "cur"                      the engine in src/ (default)
  "dp4a=cur:TR_MMA=0"        the same build with an environment setting
  "base=base"                the engine in BASE_SRC (a directory with an older engine.cu), built next to the current one
Prompt sets: "orig" = the three raw-text prompts used so far; "broad" = chat-formatted prompts (code, math, chat, prose, ...),
rendered with the fork's chat template (thinking disabled), stopping at the end-of-turn token.

modal run bench/spec_test.py --which a10 [--drafts 0,1,2,3] [--sets orig,broad] [--variants "cur;dp4a=cur:TR_MMA=0"] [--reps 2]
On a rented machine: SPEC_D=0,3,5 SPEC_SETS=orig,broad SPEC_VARIANTS=... python bench/vast/run.py spec
"""
import ctypes, json, os, subprocess, sys, time
import modal
from modal_common import VOL, GGUF, image, ARCHS
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
if os.environ.get("OLD_SRC"): _img = _img.add_local_dir(os.environ["OLD_SRC"], "/src_old")    # a third build: "old=old"
app = modal.App("bonsai25-engine-spec", image=_img)
W = f"/w/{GGUF}"
PROMPTS = ["Implement quicksort in Python and explain its complexity.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "A train leaves at 3pm travelling 60 mph; another leaves at 4pm at 80 mph on the same track. When does the second catch the first? Show your work."]
BROAD = ["Write a Python function that reads a CSV file and returns the mean of a numeric column, with error handling for missing files and bad values.",
         "Explain the difference between a mutex and a semaphore, with a short C example of each.",
         "Write a SQL query that returns the five customers with the highest total order value in the last 30 days, given tables customers(id, name) and orders(id, customer_id, amount, created_at).",
         "A rectangle's length is 3 cm more than twice its width, and its perimeter is 54 cm. Find its area. Solve step by step.",
         "What is the derivative of x^3 * ln(x)? Show each step.",
         "I'm planning a three-day trip to Kyoto in autumn. Can you suggest an itinerary?",
         "My sourdough bread keeps coming out dense and flat. What could be going wrong?",
         "Write a short poem about the sea at night.",
         "Write the opening paragraph of a mystery novel set in a snowed-in mountain hotel.",
         "Explain in simple terms how vaccines train the immune system.",
         "Summarise the causes and consequences of the 2008 financial crisis.",
         "Translate into French and German: 'The meeting has been moved to Thursday afternoon because the manager is travelling.'"]

def find(n):
    return subprocess.check_output(f"find /opt/prism -name {n} -type f | head -1", shell=True, text=True).strip()

def tokenize_all():
    """{set: [(ids, eos list)]}; orig with llama-tokenize (as before), broad through the fork's chat template"""
    import requests
    ls = find("llama-tokenize"); env = {**os.environ, "LD_LIBRARY_PATH": os.path.dirname(ls)}
    orig = []
    for q in PROMPTS:
        out = subprocess.run(f"{ls} -m {W} -p {json.dumps(q)} --ids 2>/dev/null", shell=True, capture_output=True, text=True, env=env).stdout
        orig.append((json.loads(out.strip().splitlines()[-1]), []))
    sv = find("llama-server")
    p = subprocess.Popen(f"{sv} -m {W} -ngl 0 -c 512 -np 1 --port 8098 --no-warmup --jinja > /tmp/tok.log 2>&1", shell=True, env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(sv)})
    for _ in range(600):
        try:
            if requests.get("http://127.0.0.1:8098/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(0.5)
    post = lambda path, **j: requests.post(f"http://127.0.0.1:8098/{path}", json=j, timeout=300).json()
    eos = [post("tokenize", content=s, add_special=False, parse_special=True)["tokens"][0] for s in ("<|im_end|>", "<|endoftext|>")]
    broad = []
    for q in BROAD:
        t = post("apply-template", messages=[{"role": "user", "content": q}], chat_template_kwargs={"enable_thinking": False})["prompt"]
        broad.append((post("tokenize", content=t, add_special=False, parse_special=True)["tokens"], eos))
    subprocess.run("pkill -9 -f 'port 8098'", shell=True); p.wait()
    return {"orig": orig, "broad": broad}

CHILD = r'''
import ctypes, json, sys, time
cfg = json.load(open(sys.argv[1]))
lib = ctypes.CDLL(cfg["lib"])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
hist = getattr(lib, "tr_spec_hist", None)
if hist: hist.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
e = lib.tr_load(cfg["w"].encode(), cfg["ctx"], 1)
res = []
for D in cfg["drafts"]:
    for sname, prompts in cfg["sets"].items():
        for pi, (t, eos) in enumerate(prompts):
            arr = (ctypes.c_int * len(t))(*t); out = (ctypes.c_int * (cfg["max_new"] + 8))(); st = (ctypes.c_double * 5)()
            ea = (ctypes.c_int * max(1, len(eos)))(*eos)
            n = lib.tr_generate(e, arr, len(t), cfg["max_new"], ea if eos else None, len(eos), D, out, st)
            h = (ctypes.c_double * 16)()
            if hist: hist(e, h)
            res.append({"D": D, "set": sname, "p": pi, "seq": [out[i] for i in range(n)], "st": list(st), "hist": list(h)})
print("RES", json.dumps(res), flush=True)
'''

def build(src, out, arch):
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -shared -Xcompiler -fPIC -o {out} {src}/engine.cu", shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); raise SystemExit("build " + src)

class _Tee:
    def __init__(self, a, b): self.a, self.b = a, b
    def write(self, x): self.a.write(x); self.b.write(x); self.b.flush()
    def flush(self): self.a.flush(); self.b.flush()

def body(max_new=None, ctx=4096, drafts=None, sets=None, variants=None, reps=None, log=""):
    if log:                                                     # also keep the output in the volume (detached runs): /w/logs/<log>
        os.makedirs("/w/logs", exist_ok=True); sys.stdout = _Tee(sys.stdout, open(f"/w/logs/{log}", "w"))
    try: _body(max_new, ctx, drafts, sets, variants, reps)
    finally:
        if log: sys.stdout.flush(); VOL.commit()

def _body(max_new=None, ctx=4096, drafts=None, sets=None, variants=None, reps=None):
    max_new = max_new or int(os.environ.get("SPEC_NEW", "200"))
    drafts = [int(x) for x in str(drafts or os.environ.get("SPEC_D", "0,1,2,3")).split(",")]
    sets = (sets or os.environ.get("SPEC_SETS", "orig")).split(",")
    variants = variants or os.environ.get("SPEC_VARIANTS", "cur")
    reps = int(reps or os.environ.get("SPEC_REPS", "1"))
    if 0 not in drafts: drafts = [0] + drafts
    gname = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[gname]
    vs = []                                                     # (label, lib, env)
    built = {}
    for v in variants.split(";"):
        label, _, spec = v.partition("=")
        spec = spec or label
        src, _, envs = spec.partition(":")
        if src not in built:
            built[src] = f"/tmp/l_{src}.so"; build({"base": "/src_base", "old": "/src_old"}.get(src, "/src"), built[src], arch)
        vs.append((label, built[src], dict(x.split("=", 1) for x in envs.split(",") if x)))
    toks = tokenize_all()
    toks = {s: toks[s] for s in sets}
    print(gname, {s: [len(t) for t, _ in p] for s, p in toks.items()}, "drafts", drafts, "variants", [(l, e) for l, _, e in vs], flush=True)
    allres = {}
    vs_env = [(l, e) for l, _, e in vs]
    for rep in range(reps):
        for label, lib, env in vs:
            cfg = {"lib": lib, "w": W, "ctx": ctx, "max_new": max_new, "drafts": drafts, "sets": toks}
            json.dump(cfg, open("/tmp/spec_cfg.json", "w")); open("/tmp/spec_child.py", "w").write(CHILD)
            o = subprocess.run([sys.executable, "/tmp/spec_child.py", "/tmp/spec_cfg.json"], capture_output=True, text=True, env={**os.environ, **env})
            line = [l for l in o.stdout.splitlines() if l.startswith("RES")]
            if not line: print(o.stdout[-2000:], o.stderr[-4000:]); raise SystemExit("child failed: " + label)
            allres.setdefault(label, []).append(json.loads(line[0][4:]))
            print(f"rep {rep} {label} done", flush=True)
    ref, own = {}, {}                                           # plain greedy outputs of the first variant / of each variant
    for label, runs in allres.items():
        for r in runs[0]:
            if r["D"] == 0: ref.setdefault((r["set"], r["p"]), r["seq"]); own.setdefault((label, r["set"], r["p"]), r["seq"])
    SELF = os.environ.get("SPEC_SELF", "1") != "0"              # compare a variant with its own plain greedy (different numerics, e.g. TR_KV8=1)
    def divergence(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    for label, runs in allres.items():
        print(f"===== {gname} variant {label}", flush=True)
        TIMED = "TR_SPEC_PROF" in dict(vs_env).get(label, {})
        for s in sets:
            for D in drafts:
                bad = []; other = []
                tps = []
                for ri, run in enumerate(runs):
                    rs = [r for r in run if r["D"] == D and r["set"] == s]
                    n = sum(len(r["seq"]) - 1 for r in rs); dec = sum(r["st"][4] for r in rs)
                    tps.append(n / dec)
                    for r in rs:
                        a, b = r["seq"], (own.get((label, s, r["p"])) if SELF else None) or ref[(s, r["p"])]
                        div = divergence(a, b)
                        if ri == 0 and ref[(s, r["p"])] is not b and divergence(a, ref[(s, r["p"])]) < max(len(a), len(ref[(s, r["p"])])): other.append((r["p"], divergence(a, ref[(s, r["p"])])))
                        if div < max(len(a), len(b)): bad.append((ri, r["p"], div, len(a), len(b)))
                        if ri == 0 and D: print(f"  [{s}] D={D} prompt {r['p']}: match first-divergence at {div} of {len(a)}" + ("" if len(a) == len(b) else f" (plain: {len(b)})"), flush=True)
                rs = [r for r in runs[0] if r["D"] == D and r["set"] == s]
                rounds = sum(r["st"][0] for r in rs); acc = sum(r["st"][1] for r in rs); dr = sum(r["st"][2] for r in rs)
                h = [sum(r["hist"][i] for r in rs) for i in range(9)]
                line = f"[{s}] D={D}: decode-only {sorted(tps)[len(tps) // 2]:.2f} tok/s (runs {', '.join(f'{x:.2f}' for x in tps)}); tokens {sum(len(r['seq']) for r in rs)}"
                if D: line += f"; rounds {rounds:.0f}, drafts/round {dr / max(1, rounds):.2f}, accept rate {acc / max(1, dr):.3f}, tokens/round {1 + acc / max(1, rounds):.3f}"
                if D and sum(h): line += "; P(>=k accepted) " + " ".join(f"{sum(h[k:]) / sum(h):.3f}" for k in range(1, D + 1))
                lv = [sum(r["hist"][i] for r in rs) for i in (13, 14)]
                if D and lv[0]: line += f"; leaves: chain failures with a leaf {lv[0]:.0f}, leaf kept {lv[1]:.0f} ({lv[1] / lv[0]:.3f}, {lv[1] / max(1, rounds):.3f}/round)"
                ph = [sum(r["hist"][i] for r in rs) for i in (11, 9, 10)]; nt = sum(r["hist"][12] for r in rs)
                if D and nt and TIMED: line += "; ms/round draft {:.3f} verify {:.3f} commit+catch-up {:.3f} ({:.0f} timed rounds)".format(*[x / nt * 1e3 for x in ph], nt)
                if D == 0:                                      # how many generated tokens a draft vocabulary of the first N ids covers
                    toks_all = [x for r in rs for x in r["seq"]]
                    line += "; ids below 8K/16K/32K/64K: " + "/".join(f"{sum(x < n for x in toks_all) / max(1, len(toks_all)):.3f}" for n in (8192, 16384, 32768, 65536))
                line += "; " + ("all outputs identical to plain greedy" if not bad else f"MISMATCH (run, prompt, first divergence, len, plain len): {bad}")
                if other: line += f"; differs from the first variant's plain greedy (prompt, first divergence): {other}"
                print(line, flush=True)
    print(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout, flush=True)

OPT = dict(volumes={"/w": VOL}, timeout=3600, cpu=8, memory=32768)
@app.function(gpu="T4", **OPT)
def t4(**kw): body(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): body(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): body(**kw)

@app.local_entrypoint()
def main(which: str = "t4", drafts: str = "0,1,2,3", sets: str = "orig", variants: str = "cur", reps: int = 1, max_new: int = 200, log: str = ""):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(max_new=max_new, drafts=drafts, sets=sets, variants=variants, reps=reps, log=f"{log}_{w}.txt" if log else "") for w in which.split(",")]
    for h in hs: h.get()

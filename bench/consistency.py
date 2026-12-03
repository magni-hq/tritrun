"""K=4 batched steps vs K=1 steps on the same tokens (logit agreement), and rollback replay correctness."""
import ctypes, json, os, subprocess, sys, time
import modal
from modal_common import VOL, GGUF, image, GPU, gpu_arch
app = modal.App("bonsai25-engine-consistency", image=image.add_local_python_source("modal_common")
                .add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), "/src"))
W = f"/w/{GGUF}"

@app.function(gpu=GPU, volumes={"/w": VOL}, timeout=1800, cpu=8, memory=24576)
def run(env: str = ""):
    import numpy as np
    for kv in filter(None, (env or os.environ.get("CONS_ENV", "")).split(",")): k, v = kv.split("=", 1); os.environ[k] = v   # engine settings (read when the library loads)
    print("engine env:", env or os.environ.get("CONS_ENV", ""), flush=True)
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={gpu_arch()} --use_fast_math -shared -Xcompiler -fPIC -o /tmp/l.so /src/engine.cu", shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); raise SystemExit("build")
    lib = ctypes.CDLL("/tmp/l.so")
    lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.tr_eval.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    e = lib.tr_load(W.encode(), 4096, 1)
    V = 248320
    lib.tr_test_tile.restype = ctypes.c_double; lib.tr_test_tile.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.tr_test_attn.restype = ctypes.c_double; lib.tr_test_attn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    for il in (0, 3):
        print(f"layer {il}: wide matmul vs decode matmul, max error / max|y|:", {"ABCD"[w]: [f"{lib.tr_test_tile(e, il, k, w):.1e}" for k in (9, 32, 37, 64, 65, 128)] for w in range(4)}, flush=True)
    for k in (1, 4, 9, 16, 37, 128):
        print(f"attention (K={k}) vs CPU reference, max error / max|out|:", {L: f"{lib.tr_test_attn(e, 3, L, k):.1e}" for L in (0, 5, 300, 511, 512, 513, 1500, 3000)}, flush=True)
    toks = [1024 + (i * 37) % 4000 for i in range(200)]
    lib.tr_reset.argtypes = [ctypes.c_void_p]
    def run_chunks(sizes):
        """Evaluate chunks of the given sizes; returns {position: logits} for every position whose logits are returned."""
        lib.tr_reset(e); got = {}; p = 0
        for kk in sizes:
            rows = kk if kk <= 4 else 1
            buf = (ctypes.c_float * (V * rows))()
            lib.tr_eval(e, (ctypes.c_int * kk)(*toks[p:p + kk]), kk, p, buf)
            a = np.frombuffer(buf, dtype=np.float32).reshape(rows, V)
            for r in range(rows): got[p + kk - rows + r] = a[r].copy()
            p += kk
        return got
    ref = run_chunks([1] * 140)
    ref2 = run_chunks([1] * 140)
    print("K=1 run-to-run max diff", max(float(np.abs(ref[i] - ref2[i]).max()) for i in ref), flush=True)
    for name, sizes in {"K=2": [2] * 70, "K=4": [4] * 35, "K=8": [8] * 17, "K=9": [9] * 15, "K=33": [33] * 4, "K=64": [64, 64], "K=128": [128],
                        "64+36+then 1s": [64, 36] + [1] * 40, "17+then 4s": [17] + [4] * 30}.items():
        g = run_chunks(sizes)
        d = {i: float(np.abs(g[i] - ref[i]).max()) for i in g}
        am = sum(int(g[i].argmax() == ref[i].argmax()) for i in g)
        print(f"{name}: positions {len(g)} max|logit diff| {max(d.values()):.6f} same argmax {am}/{len(g)}", flush=True)
    # narrow steps: the logits of every token of the step (verification of up to 7 drafts reads all of them)
    if hasattr(lib, "tr_eval_all"):
        lib.tr_eval_all.restype = ctypes.c_int
        lib.tr_eval_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        buf8 = (ctypes.c_float * (V * 8))()
        for kk in range(2, 9):
            lib.tr_reset(e); got = {}; p = 0
            while p + kk <= 140:
                rows = lib.tr_eval_all(e, (ctypes.c_int * kk)(*toks[p:p + kk]), kk, p, buf8)
                a = np.frombuffer(buf8, dtype=np.float32)[: V * rows].reshape(rows, V)
                for r in range(rows): got[p + kk - rows + r] = a[r].copy()
                p += kk
            d = max(float(np.abs(got[i] - ref[i]).max()) for i in got)
            am = sum(int(got[i].argmax() == ref[i].argmax()) for i in got)
            print(f"K={kk} all rows: positions {len(got)} max|logit diff| {d:.6f} same argmax {am}/{len(got)}", flush=True)
    # draft trees: steps of a chain plus leaves (runner-up drafts of depths 1 .. ns); the kept rows end with a chain row or with a leaf,
    # whose recurrent inputs, key/value and hidden state move to its depth's row before the replay.  Every kept row's logits are compared
    # with K=1 steps over the tokens actually kept (the path), and so is every later step (a wrong rollback would show up there).
    if hasattr(lib, "tr_eval_tree"):
        lib.tr_eval_tree.restype = ctypes.c_int
        lib.tr_eval_tree.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
        buf8 = (ctypes.c_float * (V * 8))()
        # (chain rows, leaves, outcome): outcome j >= 0 = the leaf of depth j + 1 is kept; -k = the first k chain rows are kept
        cases = [(3, 2, 0), (3, 2, 1), (4, 3, 2), (4, 3, -2), (4, 3, -4), (2, 1, 0), (5, 3, 1), (4, 2, -1), (6, 2, 0), (5, 3, -5), (4, 3, 0), (3, 1, -3)]
        lib.tr_reset(e); path, got, leafpos, cur, ci, ok = [], {}, set(), 0, 0, True
        while len(path) < 130:
            nc, ns, oc = cases[ci % len(cases)]; ci += 1
            chain = toks[cur:cur + nc]
            leaves = [1024 + (toks[cur + j + 1] * 7 + 101) % 4000 for j in range(ns)]
            leaves = [x if x != toks[cur + j + 1] else x + 1 for j, x in enumerate(leaves)]
            p = len(path)
            if oc >= 0: kept, leaf = oc + 2, nc + oc
            else: kept, leaf = -oc, -1
            rows = lib.tr_eval_tree(e, (ctypes.c_int * (nc + ns))(*(chain + leaves)), nc + ns, ns, p, buf8, kept, leaf)
            if rows < 0: continue                               # (cards whose wide narrow steps return only the last row)
            a = np.frombuffer(buf8, dtype=np.float32)[: V * rows].reshape(rows, V)
            if leaf >= 0:
                for r in range(kept - 1): got[p + r] = a[r].copy()
                got[p + kept - 1] = a[leaf].copy(); leafpos.add(p + kept - 1)
                path += chain[:kept - 1] + [leaves[oc]]
            else:
                for r in range(kept): got[p + r] = a[r].copy()
                path += chain[:kept]
            cur += kept
        if got:
            lib.tr_reset(e); refp = {}
            buf1 = (ctypes.c_float * V)()
            for i, t in enumerate(path):
                lib.tr_eval(e, (ctypes.c_int * 1)(t), 1, i, buf1); refp[i] = np.frombuffer(buf1, dtype=np.float32).copy()
            dl = [float(np.abs(got[i] - refp[i]).max()) for i in got if i in leafpos]
            dc = [float(np.abs(got[i] - refp[i]).max()) for i in got if i not in leafpos]
            am = sum(int(got[i].argmax() == refp[i].argmax()) for i in got)
            print(f"tree steps: positions {len(got)} (leaf rows {len(dl)}) max|logit diff| leaf rows {max(dl) if dl else 0:.6f} chain rows {max(dc):.6f} same argmax {am}/{len(got)}", flush=True)
@app.local_entrypoint()
def main(env: str = ""): run.remote(env)

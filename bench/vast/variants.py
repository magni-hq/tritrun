"""Compile-flag variants of the engine on a rented machine: per-kernel profile of one 2048-token prefill for each.

python bench/vast/variants.py "name:-DFLAG=1 -DOTHER=2" "other:..."     (after bench/vast/setup.sh; needs /tmp/ptoks.json from prefill.py)
"""
import os, subprocess, sys
ARCH = subprocess.check_output("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, text=True).strip().replace(".", "")
CHILD = r'''
import ctypes, json, os, sys, time
toks = json.load(open("/tmp/ptoks.json"))[:2048]
lib = ctypes.CDLL(sys.argv[1])
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_generate.restype = ctypes.c_int
lib.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
lib.tr_prof_dump.argtypes = [ctypes.c_int]
e = lib.tr_load(b"/w/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", 4096, 0)
arr = (ctypes.c_int * len(toks))(*toks); out = (ctypes.c_int * 8)(); st = (ctypes.c_double * 8)()
for rep in range(2): lib.tr_generate(e, arr, len(toks), 1, None, 0, 0, out, st)
lib.tr_prof_dump(2)
'''
open("/tmp/vchild.py", "w").write(CHILD)
for v in sys.argv[1:]:
    name, flags = v.split(":", 1)
    so = f"/tmp/v_{name}.so"
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch=sm_{ARCH} --use_fast_math -shared -Xcompiler -fPIC {flags} -o {so} /src/engine.cu", shell=True, capture_output=True, text=True)
    if r.returncode: print(name, "BUILD", r.stderr[-1500:]); continue
    o = subprocess.run([sys.executable, "/tmp/vchild.py", so], capture_output=True, text=True, env={**os.environ, "TR_PROF": "1"})
    keep = [l for l in o.stderr.splitlines() if any(k in l for k in ("gdn", "gate", "conv", "prep", "attn", "mvm"))]
    print(f"== {name} {flags}\n" + "\n".join(keep[-14:]), flush=True)

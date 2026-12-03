"""Draft-tree costs on one GPU: ms of a verification step of K rows with ns leaves, and of a round (draft chain + step), per context.

On a rented machine:  python bench/tree_ms.py [lib.so] [ctx positions, e.g. 200,16000]   (builds /src/engine.cu when no lib is given)
"""
import ctypes, os, subprocess, sys
lib_path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".so") else None
poss = [int(x) for x in (sys.argv[-1] if len(sys.argv) > 1 and not sys.argv[-1].endswith(".so") else "200").split(",")]
if not lib_path:
    arch = subprocess.check_output("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, text=True).strip().replace(".", "")
    lib_path = "/tmp/tree_ms.so"
    subprocess.run(f"nvcc -O3 -std=c++17 -arch=sm_{arch} --use_fast_math -shared -Xcompiler -fPIC -o {lib_path} /src/engine.cu", shell=True, check=True)
lib = ctypes.CDLL(lib_path)
lib.tr_load.restype = ctypes.c_void_p; lib.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.tr_tree_ms.restype = ctypes.c_double; lib.tr_tree_ms.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5
e = lib.tr_load(b"/w/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", max(poss) + 512, 1)
cfg = [(2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (4, 1), (5, 1), (5, 2), (6, 2), (7, 3), (6, 1), (8, 3), (8, 2)]
for pos in poss:
    for K, ns in cfg:
        st = [lib.tr_tree_ms(e, K, ns, pos, -1, 30) for _ in range(3)]
        rd = [lib.tr_tree_ms(e, K, ns, pos, ns, 30) for _ in range(3)]
        print(f"pos {pos} K {K} leaves {ns} (drafts {K - 1 - ns}): step {min(st):.3f} ms, round (drafts + step) {min(rd):.3f} ms", flush=True)

"""Narrow-step matmul lab: times the narrow kernels alone on random data (one matrix shape, column partitions as the engine picks them),
the dp4a kernels against the tensor-core kernel at 1..8 tokens, and variants of the latter made by text replacement in the source.
Times are for back-to-back launches of one kernel, so launch overhead is amortised; matrices are larger than L2.

modal run bench/narrow_lab.py --which a10 [--shapes "34816x40,5120x48,5120x136,16384x40"] [--variants base,...]
"""
import os, re, subprocess, sys
import modal
from modal_common import image, ARCHS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
app = modal.App("bonsai25-engine-narrowlab", image=image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src"))

MAIN = r'''
#include "engine.cu"
int main(int argc, char** argv) {
    const int rows = atoi(argv[1]), G = atoi(argv[2]), parts = atoi(argv[3]), which = atoi(argv[4]), K = atoi(argv[5]), wg = atoi(argv[6]);
    const int yrows = (rows + 1023) / 1024 * 1024;
    u32* W; signed char* A; float* d8; int* sa; float* Y; ssq_t* ss;
    std::vector<u32> hw((size_t) yrows * G * 7); srand(1);
    for (auto& v : hw) v = ((u32) rand() << 17) ^ ((u32) rand() << 2) ^ rand();
    for (size_t i = 6; i < hw.size(); i += 7) hw[i] = (hw[i] & 0xFFFFu) | 0x2C000000u;   // finite group scales
    std::vector<signed char> ha((size_t) 8 * G * 128); for (auto& v : ha) v = (signed char) (rand() % 255 - 127);
    std::vector<float> hd((size_t) 8 * G * 4, 0.01f); std::vector<int> hs((size_t) 8 * G * 4, 5); std::vector<ssq_t> hq(8, 1ull << 30);
    CK((cudaMalloc)((void**) &W, hw.size() * 4)); CK((cudaMalloc)((void**) &A, ha.size())); CK((cudaMalloc)((void**) &d8, hd.size() * 4)); CK((cudaMalloc)((void**) &sa, hs.size() * 4));
    CK((cudaMalloc)((void**) &Y, (size_t) 8 * parts * yrows * 4)); CK((cudaMalloc)((void**) &ss, 8 * 8));
    CK(cudaMemcpy(W, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(A, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sa, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ss, hq.data(), 8 * 8, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    GateArgs ga{};
    auto launch = [&]() {
        if (which == 0) {           // dp4a, the engine's configuration for K
            if (K == 1) mvm_kernel<1, 256, 1, true, false><<<dim3(yrows / 256, parts), 256, MVM_SMEM(1, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
            else if (K == 2) mvm_kernel<2, 256, 1, true, false><<<dim3(yrows / 256, parts), 256, MVM_SMEM(2, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
            else if (K <= 4) mvm_kernel<4, 128, 4, false, false><<<dim3(yrows / 512, parts), 128, MVM_SMEM(4, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
            else mvm_kernel<8, 256, 4, false, false><<<dim3(yrows / 1024, parts), 256, MVM_SMEM(8, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
        } else {
            MMA_LAUNCH
        }
    };
    for (int warm = 0; warm < 2; ++warm) {
        const int N = warm ? 200 : 50;
        CK(cudaStreamSynchronize(st)); const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) launch();
        CK(cudaStreamSynchronize(st));
        const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / N * 1e6;
        if (warm) printf("TIME %8.2f us  %6.1f GB/s\n", us, (double) yrows * G * 28 / us / 1e3);
    }
    CK(cudaGetLastError());
}
'''
# the tensor-core launch of the current source (overridable by variants)
MMA_LAUNCH = ("{ const size_t sm = (size_t) wg * MMA_GB * 16; "
              "mvm_mma_kernel<1, false><<<dim3(yrows / 256, parts), 256, sm, st>>>(W, A, d8, sa, Y, G, parts, yrows, K, ss, ga, wg, 4); }")

LB = ("__global__ __launch_bounds__(256, 2) void mvm_mma_kernel", "__global__ __launch_bounds__(256, 3) void mvm_mma_kernel")   # lb3: 3 blocks per SM
FLOAT = ("""                            const float x = __int_as_float(D[p]) - F_MAGIC_F;                // = (float) (isum - ss), exactly
                            if (q == 0) fp[j][f][p] = 0.0f;
                            fp[j][f][p] += ((p & 1) ? s1 : s0) * x;""",
         """                            if (q == 0) fp[j][f][p] = 0.0f;
                            fp[j][f][p] += __int_as_float(D[p]);""")
STAGE = [("uint4 (*stg)[2][2][16] = sD[wp];", "uint4 (*stg)[2][2][16] = sD[wp]; u32 sink[RT]; for (int j_ = 0; j_ < RT; ++j_) sink[j_] = 0u;"),
         ("""                    stg[j][lane >> 4][0][lane & 15] = v0;
                    stg[j][lane >> 4][1][lane & 15] = v1;""", "                    sink[j] += v0.x ^ v0.y ^ v0.z ^ v0.w ^ v1.x ^ v1.y ^ v1.z ^ v1.w;"),
         ("ldsm_x4(Af, &stg[j][f][lane >> 4][lane & 15]);", "Af[0] = sink[j] ^ f; Af[1] = sink[j] + f; Af[2] = sink[j] - f; Af[3] = sink[j] | f;")]
SYNC = ("                __syncwarp();                                   // the previous sub-block's fragments have been read\n", "")
VARIANTS = {                                                    # name: (source replacements, launch or None)
    "base": ([], None),
    "lb3": ([LB], None),
    "nofloat": ([FLOAT], None),
    "nostage": (STAGE, None),
    "nostage_nofloat": ([FLOAT] + STAGE, None),
    "dp4a4pf": ([], "{ if (K <= 4) mvm_kernel<4, 256, 1, true, false><<<dim3(yrows / 256, parts), 256, MVM_SMEM(4, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga); }"),
    "dp4a4r2": ([], "{ if (K <= 4) mvm_kernel<4, 256, 2, true, false><<<dim3(yrows / 512, parts), 256, MVM_SMEM(4, G, parts), st>>>(W, A, d8, sa, Y, G, parts, yrows, ss, ga); }"),
    "rt2": ([], "{ const size_t sm = (size_t) wg * MMA_GB * 16; mvm_mma_kernel<2, false><<<dim3(yrows / 512, parts), 256, sm, st>>>(W, A, d8, sa, Y, G, parts, yrows, K, ss, ga, wg, 4); }"),
}

def build(arch, variant, spec):
    reps, launch = spec
    src = open("/src/engine.cu").read()
    for a, b in reps:
        if a not in src: print(f"variant {variant}: pattern not found: {a[:80]}"); return None
        src = src.replace(a, b)
    d = f"/tmp/nl_{variant}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/engine.cu", "w").write(src)
    subprocess.run(f"cp /src/gguf.hpp {d}/", shell=True)
    open(f"{d}/main.cu", "w").write(MAIN.replace("MMA_LAUNCH", launch or MMA_LAUNCH))
    r = subprocess.run(f"nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -o {d}/lab {d}/main.cu -Xptxas -v", shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); return None
    ls = r.stderr.splitlines()
    regs = [" ".join(x.strip() for x in ls[i:i + 4]) for i, l in enumerate(ls) if "Compiling entry" in l and "mvm_mma" in l and "Lb0E" in l]
    for x in regs:
        m = re.search(r"Used (\d+) registers", x); sp = re.search(r"(\d+) bytes spill stores", x)
        print(f"  [{variant}] {x.split(chr(39))[1][:40]}: regs {m.group(1) if m else '?'} spill {sp.group(1) if sp else '?'}", flush=True)
    return f"{d}/lab"

def run(shapes="34816x40,5120x136,5120x48,16384x40", variants="base", ks="1,2,4,8", wg=16):
    g = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
    arch = ARCHS[g]
    print("=====", g, flush=True)
    labs = {v: build(arch, v, VARIANTS[v]) for v in variants.split(",")}
    ref = next(l for l in labs.values() if l)
    for shp in shapes.split(","):
        rows, G = map(int, shp.split("x"))
        # the engine's K = 1 partitions: auto_parts with PARTS_HALF 2, then eff_parts
        sms = {"sm_75": 40, "sm_86": 72, "sm_89": 58, "sm_120": 170}[arch]
        chunks = (rows + 1023) // 1024
        parts = 1 if chunks > 100 else min(G, max(1, (sms + chunks - 1) // chunks))
        parts = min(G, max(parts, (G + 39) // 40))
        for K in map(int, ks.split(",")):
            out = subprocess.run(f"{ref} {rows} {G} {parts} 0 {K} {wg}", shell=True, capture_output=True, text=True).stdout.strip()
            print(f"{shp} parts {parts} K={K} dp4a: {out}", flush=True)
            for v, lab in labs.items():
                if not lab: continue
                out = subprocess.run(f"{lab} {rows} {G} {parts} 1 {K} {wg}", shell=True, capture_output=True, text=True)
                print(f"{shp} parts {parts} K={K} mma[{v}]: {out.stdout.strip()} {out.stderr.strip()[-200:]}", flush=True)

OPT = dict(timeout=1800, cpu=4, memory=16384)
@app.function(gpu="T4", **OPT)
def t4(**kw): run(**kw)
@app.function(gpu="L4", **OPT)
def l4(**kw): run(**kw)
@app.function(gpu="A10", **OPT)
def a10(**kw): run(**kw)

@app.local_entrypoint()
def main(which: str = "a10", shapes: str = "34816x40,5120x136,5120x48,16384x40", variants: str = "base", ks: str = "1,2,4,8", wg: int = 16):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[w].spawn(shapes=shapes, variants=variants, ks=ks, wg=wg) for w in which.split(",")]
    for h in hs: h.get()

"""Wide-step (prefill) matmul lab: the four matrix shapes of a layer on random weights and activations, without loading the model.

For each shape it checks the wide kernel against the decode kernel token by token (max error / max |y|, as tr_test_tile) and times
it alone (us per call, TMAC/s, % of the INT8 tensor peak).  With BASE_SRC=<dir with an older src/> the old engine's wide kernel is
timed next to it in the same container.  Variants are compile flags: --variants "name:-DWIDE_NWARP=4;other:-D...".

modal run bench/wide_lab.py --which t4,l4 [--k 128] [--variants ...]      (on a rented machine: python bench/wide_lab.py local ...)
"""
import os, re, subprocess, sys, time
import modal
from modal_common import image, gpu_arch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_img = image.add_local_python_source("modal_common").add_local_dir(os.path.join(ROOT, "src"), "/src")
if os.environ.get("BASE_SRC"): _img = _img.add_local_dir(os.environ["BASE_SRC"], "/src_base")
app = modal.App("bonsai25-prefill-lab", image=_img)

MAIN = r'''
#include "engine.cu"
#include <random>
struct Shape { const char* name; int rows, cols; };
static int lab_parts(int rows, int G, int K, int nsm, int R) {             // Engine::wide_parts with wide_cap = 34816
    const int yrows = rows, nb = yrows / R; int best = 1; double be = 0;
    for (int p = 1; p * yrows <= 34816 && G / p >= 8; ++p) { const double e = (double) nb * p / ((double) nsm * ((nb * p + nsm - 1) / nsm)); if (e > be + 0.01) { be = e; best = p; } }
    return best;
}
static int lab_nw = 8;
#ifdef WIDE_RF
static int lab_cfg(int yrows, int G, int nsm) {                          // Engine::wide_cfg with wide_cap = 34816 (LAB_NW forces the block size)
    int best = 1, bnw = 8; double be = 0;
#ifndef LAB_NW_FORCE
#define LAB_NW_FORCE 0                                                    // a variant's forced block size (-DLAB_NW_FORCE=8)
#endif
    const int fnw = getenv("LAB_NW") ? atoi(getenv("LAB_NW")) : LAB_NW_FORCE;
    for (int nw : { 8, 4, 7 }) {                                          // the engine's choice among 8 and 4 (7 only when forced)
        if (nw == 7 && fnw != 7) continue;
        if (fnw ? fnw != nw : (nw == 4 && nsm < 128)) continue;
        const int nb = (yrows + WIDE_ROWS(nw) - 1) / WIDE_ROWS(nw);
        for (int p = 1; p * yrows <= 34816 && G / p >= 8; ++p) {
            const double e = (double) yrows / WIDE_ROWS(nw) * p / ((double) nsm * ((nb * p + nsm - 1) / nsm));
            if (e > be + 0.01) { be = e; best = p; bnw = nw; }
        }
    }
    lab_nw = bnw; return best;
}
#endif
int main(int argc, char** argv) {
    const int K = atoi(argv[1]), check = atoi(argv[2]), reps = atoi(argv[3]);
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); const int nsm = pr.multiProcessorCount;
    const Shape shapes[] = { { "C 34816x5120", 34816, 5120 }, { "A 16384x5120", 16384, 5120 }, { "B 5120x6144", 5120, 6144 }, { "D 5120x17408", 5120, 17408 } };
    std::mt19937 rng(7);
    signed char* A; float* d8; int* sa; float2* ws = nullptr; float* x; float* sg; float* Y; float* Yn;
    CK((cudaMalloc)((void**) &A, (size_t) KMAX * 136 * 144)); CK((cudaMalloc)((void**) &d8, (size_t) KMAX * 136 * 16)); CK((cudaMalloc)((void**) &sa, (size_t) KMAX * 136 * 16));
    LAB_ALLOC_WS
    CK((cudaMalloc)((void**) &x, (size_t) KMAX * 17408 * 4)); CK((cudaMalloc)((void**) &sg, 17408 * 4));
    CK((cudaMalloc)((void**) &Y, (size_t) 34816 * KMAX * 4 * 2)); CK((cudaMalloc)((void**) &Yn, (size_t) 34816 * 4 * 4));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    double tot_us = 0, tot_mac = 0;
    for (const Shape& sh : shapes) {
        const int rows = sh.rows, cols = sh.cols, G = cols / 128, chunks = rows / CH;
        std::vector<u32> hw((size_t) chunks * G * 7 * CH);
        std::uniform_int_distribution<int> tr(0, 242); std::uniform_real_distribution<float> du(0.002f, 0.03f), dx(-1.0f, 1.0f);
        for (size_t i = 0; i < hw.size(); ++i) {
            const size_t q = (i / CH) % 7;
            if (q < 6) hw[i] = (u32) tr(rng) | ((u32) tr(rng) << 8) | ((u32) tr(rng) << 16) | ((u32) tr(rng) << 24);
            else { const half h = __float2half(du(rng)); unsigned short b; memcpy(&b, &h, 2); hw[i] = (u32) tr(rng) | ((u32) tr(rng) << 8) | ((u32) b << 16); }
        }
        std::vector<float> hx((size_t) K * cols), hs(cols);
        for (auto& v : hx) { const float u = dx(rng); v = u * u * u * 4.0f; }
        for (auto& v : hs) v = (rng() & 1) ? 1.0f : -1.0f;
        // copies of the weights, rotated through so that they are read from DRAM as in the engine (L2 holds up to 96 MB on some cards)
        const size_t nw = hw.size(); const int ncopy = std::max(2, (int) ((3.0 * pr.l2CacheSize) / (nw * 4.0)) + 1);
        u32* Wbase; CK((cudaMalloc)((void**) &Wbase, nw * 4 * ncopy));
        for (int c = 0; c < ncopy; ++c) CK(cudaMemcpy(Wbase + nw * c, hw.data(), nw * 4, cudaMemcpyHostToDevice));
        u32* W = Wbase;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sg, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        PrepArgs a{}; a.src = x; a.signs = sg; a.n = cols; a.G = G; a.wide = 1; a.A = A; a.d8 = d8; a.sa = sa; LAB_SET_WS
        prep_kernel<<<dim3(cols / 1024, K), 256, 0, st>>>(a, 3);
        const int parts = LAB_PARTS, yrows = rows;
        auto launch = [&]() { LAB_LAUNCH; };
        launch(); CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
        double err = -1;
        if (check) {
            std::vector<float> yp((size_t) K * parts * yrows); CK(cudaMemcpy(yp.data(), Y, yp.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> wide((size_t) K * rows, 0.0);
            for (int k = 0; k < K; ++k) for (int q = 0; q < parts; ++q) for (int r = 0; r < rows; ++r) wide[(size_t) k * rows + r] += yp[((size_t) k * parts + q) * yrows + r];
            double scale = 0; for (double v : wide) scale = std::max(scale, std::fabs(v));
            err = 0;
            for (int k = 0; k < K; k += check) {
                PrepArgs b{}; b.src = x + (size_t) k * cols; b.signs = sg; b.n = cols; b.G = G; b.wide = LAB_REF_WIDE; b.A = A; b.d8 = d8; b.sa = sa;
                prep_kernel<<<dim3(cols / 1024, 1), 256, 0, st>>>(b, 3);
                GateArgs ga{};
                mvm_kernel<1, 512, 2, true, false><<<dim3(chunks, 1), 512, MVM_SMEM(1, G, 1), st>>>(W, A, d8, sa, Yn, G, 1, yrows, nullptr, ga);
                std::vector<float> one(rows); CK(cudaMemcpy(one.data(), Yn, rows * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < rows; ++r) err = std::max(err, std::fabs(one[r] - wide[(size_t) k * rows + r]) / scale);
            }
            prep_kernel<<<dim3(cols / 1024, K), 256, 0, st>>>(a, 3);       // the wide records again (the check overwrote them)
        }
        for (int i = 0; i < 5; ++i) { W = Wbase + nw * (i % ncopy); launch(); }
        CK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st)); for (int i = 0; i < reps; ++i) { W = Wbase + nw * (i % ncopy); launch(); } CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); const double us = ms * 1e3 / reps, mac = (double) rows * cols * K;
        tot_us += us; tot_mac += mac;
        int clk = 0; CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
        const double peak = (double) nsm * 1024 * clk * 1e3;      // INT8 MAC/s at the boost clock (1024 per SM and clock: sm_75 .. sm_120 dense)
        printf("LAB %-14s K=%d nw=%d parts=%d  %8.1f us  %6.2f TMAC/s  %5.1f%% of int8 peak  err %.1e\n", sh.name, K, lab_nw, parts, us, mac / us / 1e6, 100 * mac / us / 1e-6 / peak, err);
        CK((cudaFree)(Wbase));
    }
    printf("LAB layer total %.1f us  %.2f TMAC/s\n", tot_us, tot_mac / tot_us / 1e6);
}
'''
OURS = dict(LAB_REF_WIDE="2", LAB_ALLOC_WS="", LAB_SET_WS="", LAB_PARTS="lab_cfg(rows, G, nsm)",
            LAB_LAUNCH="float* y = Y; const ssq_t* ss = nullptr; const int cc = pr.major; "
                       "if (K <= 32) { if (lab_nw == 8) LAB_GO(4, 8) else if (lab_nw == 7) LAB_GO(4, 7) else LAB_GO(4, 4) } "
                       "else if (K <= 64) { if (lab_nw == 8) LAB_GO(8, 8) else if (lab_nw == 7) LAB_GO(8, 7) else LAB_GO(8, 4) } "
                       "else { if (lab_nw == 8) LAB_GO(16, 8) else if (lab_nw == 7) LAB_GO(16, 7) else LAB_GO(16, 4) }")
LAB_GO = ("#ifndef WIDE_NWX\n#define WIDE_NWX 1\n#endif\n#define LAB_GO(TF, NW) { const size_t sm_ = wide_smem((TF) * 8, WIDE_ROWS(NW), cc); "
          "CK(cudaFuncSetAttribute(mvm_wide_kernel<TF, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_)); "
          "mvm_wide_kernel<TF, NW><<<dim3((yrows + WIDE_ROWS(NW) - 1) / WIDE_ROWS(NW), parts), NW * WIDE_NWX * 32, sm_, st>>>(W, (const uint4*) A, y, G, yrows, K, ss, parts); }\n")
BASE = dict(LAB_REF_WIDE="0", LAB_ALLOC_WS="", LAB_SET_WS="", LAB_PARTS="lab_parts(rows, G, K, nsm, (K <= 32 ? tile_rows(32) : (K <= 64 ? tile_rows(64) : tile_rows(128))))",
            LAB_LAUNCH="if (K <= 32) mvm_tile_kernel<32><<<dim3(yrows / tile_rows(32), parts), TILE_NT, 0, st>>>(W, A, d8, sa, Y, G, yrows, K, nullptr, parts); "
                       "else if (K <= 64) mvm_tile_kernel<64><<<dim3(yrows / tile_rows(64), parts), TILE_NT, 0, st>>>(W, A, d8, sa, Y, G, yrows, K, nullptr, parts); "
                       "else mvm_tile_kernel<128><<<dim3(yrows / tile_rows(128), parts), TILE_NT, 0, st>>>(W, A, d8, sa, Y, G, yrows, K, nullptr, parts)")

def build(src_dir, out, macros, flags, arch):
    os.makedirs(out, exist_ok=True)
    m = MAIN.replace('#include "engine.cu"\n', '#include "engine.cu"\n' + (LAB_GO if "LAB_GO" in macros["LAB_LAUNCH"] else ""))
    for k, v in macros.items(): m = m.replace(k, v)
    for f in ("engine.cu", "gguf.hpp"): open(f"{out}/{f}", "w").write(open(f"{src_dir}/{f}").read())
    open(f"{out}/main.cu", "w").write(m)
    r = subprocess.run(f"cd {out} && nvcc -O3 -std=c++17 -arch={arch} --use_fast_math -Xptxas -v {flags} -o lab main.cu", shell=True, capture_output=True, text=True)
    if r.returncode: print("BUILD FAILED", out, r.stderr[-3000:], flush=True); return None
    for chunk in r.stderr.split("Compiling entry function")[1:]:
        name = chunk.split("'")[1]
        if "mvm_wide" not in name and "mvm_tile" not in name: continue
        rg = re.search(r"Used (\d+) registers", chunk); sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", chunk)
        print(f"  {out}: {name[:44]} regs {rg.group(1) if rg else '?'} spill st/ld {sp.groups() if sp else '?'}", flush=True)
    if os.environ.get("LAB_SASS"):                              # opcode histogram of the widest kernel (the whole function)
        sass = subprocess.run(f"cuobjdump -sass -fun '{os.environ['LAB_SASS']}' {out}/lab", shell=True, capture_output=True, text=True).stdout
        ops = {}
        for line in sass.splitlines():
            m = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
            if m: op = m.group(1).split(".")[0]; ops[op] = ops.get(op, 0) + 1
        print(f"  {out}: SASS ops", sorted(ops.items(), key=lambda x: -x[1])[:28], flush=True)
        if os.environ.get("LAB_SASS_SEQ"):                      # the instruction sequence from the first to the last IMMA, run-length encoded
            seq = [re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", l).group(1).split(".")[0] for l in sass.splitlines()
                   if re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", l)]
            im = [i for i, o in enumerate(seq) if o == "IMMA"]
            if im:
                body = seq[max(0, im[0] - 40):im[-1] + 40]; rle = []
                for o in body:
                    if rle and rle[-1][0] == o: rle[-1][1] += 1
                    else: rle.append([o, 1])
                print(f"  {out}: SASS loop", " ".join(f"{o}x{n}" if n > 1 else o for o, n in rle), flush=True)
    return f"{out}/lab"

def run(k="128", variants="", check="1", reps="20", sass=""):
    if sass: os.environ["LAB_SASS"] = sass.lstrip("+")
    if sass.startswith("+"): os.environ["LAB_SASS_SEQ"] = "1"
    arch = gpu_arch()
    g = subprocess.check_output("nvidia-smi --query-gpu=name,power.limit,clocks.max.sm --format=csv,noheader", shell=True, text=True).strip()
    print("GPU", g, flush=True)
    todo = [("ours", "/src", OURS, "")]
    for v in [v for v in variants.split(";") if v]:
        n, fl = v.split(":", 1); todo.append((n, "/src", OURS, fl))
    if os.path.exists("/src_base/engine.cu"):                   # a base with mvm_wide_kernel (per-32 activation scales): our launch, its reference
        todo.append(("base", "/src_base", dict(OURS, LAB_REF_WIDE="0") if "mvm_wide_kernel" in open("/src_base/engine.cu").read() else BASE, ""))
    bins = [(n, build(src, f"/tmp/lab_{n}", mac, fl, arch)) for n, src, mac, fl in todo]
    for K in [int(x) for x in k.split(",")]:
        for rnd in range(2 if len(bins) > 1 else 1):            # alternate the builds, twice
            for n, b in bins:
                if not b: continue
                p = subprocess.Popen(f"{b} {K} {check if rnd == 0 else 0} {reps}", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                smp = []                                        # SM clock (MHz) and power (W) while it runs
                while p.poll() is None:
                    try: smp.append([float(x) for x in subprocess.check_output("nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits", shell=True, text=True).split(",")])
                    except Exception: pass
                    time.sleep(0.1)
                out = p.stdout.read()
                smp = sorted(smp[len(smp) // 3:]) or [[0, 0]]
                for line in out.splitlines():
                    if line.strip(): print(f"[{g.split(',')[0]}] {n}: {line}", flush=True)
                print(f"[{g.split(',')[0]}] {n}: clock/power median {smp[len(smp) // 2]}", flush=True)

OPT = dict(timeout=1800, cpu=4, memory=16384)
@app.function(gpu="T4", **OPT)
def t4(k, variants, check, reps, sass): run(k, variants, check, reps, sass)
@app.function(gpu="L4", **OPT)
def l4(k, variants, check, reps, sass): run(k, variants, check, reps, sass)
@app.function(gpu="A10", **OPT)
def a10(k, variants, check, reps, sass): run(k, variants, check, reps, sass)

@app.local_entrypoint()
def main(which: str = "t4", k: str = "128", variants: str = "", check: str = "1", reps: str = "20", sass: str = ""):
    hs = [{"t4": t4, "l4": l4, "a10": a10}[n].spawn(k, variants, check, reps, sass) for n in which.split(",")]
    for h in hs:
        try: h.get()
        except Exception as ex: print("FAILED", repr(ex)[:500])

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "local":
    a = dict(x.split("=", 1) for x in sys.argv[2:])
    run(**a)

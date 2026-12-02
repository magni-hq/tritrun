// Narrow matmul lab: times the K = 1..8 matmul kernels on random weights of every trunk shape with the L2 cold (consecutive launches
// read different copies of the matrix, enough of them to overflow the L2), next to a plain streaming read of the same copies, and checks
// that every variant's partial sums are bit-identical to the reference kernel's.  Built and run by bench/mvm_lab.py.
//   lab [shapes=A_dn,A_at,B,C,D,LM] [K=1,2] [variants=base,...] [parts=p1,p2,..] [reps=3] [iso]
// parts: column partitions to sweep instead of the engine's choice; iso: also time single launches with the L2 flushed before each
// Caution: cycling copies of one matrix does not reproduce a decode step (on the RTX 5090 the lab showed 12% for the no-L1-allocate
// loads, the step 0%): decide on whole steps with bench/mvm_steps.py; use the lab for bit-exactness and first screening.
#include "engine.cu"
#include <cinttypes>

__global__ void lab_fill_w(u32* p, size_t n, u32 seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        u32 x = (u32) ((i * 0x9E3779B97F4A7C15ull) >> 32) ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        const u32 b0 = (x & 0xFF) % 243, b1 = ((x >> 8) & 0xFF) % 243, b2 = ((x >> 16) & 0xFF) % 243, b3 = (x >> 24) % 243;
        u32 v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((i / CH) % 7 == 6) v = (v & 0xFFFFu) | ((0x2000u + ((x >> 7) & 0xFFFu)) << 16);     // bytes 26, 27: a small positive fp16 scale
        p[i] = v;
    }
}

struct Lab { Engine* e; const u32* w; float* y; int K, G, parts, yrows; const ssq_t* ss; GateArgs ga; };
typedef void (*Go)(Lab&);

// main's dispatch (mvm_kernel)
template <int K, int NT, int RPT, bool PF> void go_base(Lab& l) {
    const int nb = l.yrows / (NT * RPT); GateArgs ga = l.ga; ga.gy = ga.out ? (GATE96 + nb - 1) / nb : 0;
    if (ga.gy) mvm_kernel<K, NT, RPT, PF, true><<<dim3(nb, l.parts + ga.gy), NT, MVM_SMEM(K, l.G, l.parts), l.e->st>>>(l.w, l.e->A, l.e->d8, l.e->sa, l.y, l.G, l.parts, l.yrows, l.ss, ga);
    else mvm_kernel<K, NT, RPT, PF, false><<<dim3(nb, l.parts), NT, MVM_SMEM(K, l.G, l.parts), l.e->st>>>(l.w, l.e->A, l.e->d8, l.e->sa, l.y, l.G, l.parts, l.yrows, l.ss, ga);
}
template <int K, int NT, int RPT, int PFD, int LP> void go_vec(Lab& l) {
    const int nb = l.yrows / (NT * RPT); GateArgs ga = l.ga; ga.gy = ga.out ? (GATE96 + nb - 1) / nb : 0;
    if (ga.gy) mvm_vec_kernel<K, NT, RPT, PFD, LP, true><<<dim3(nb, l.parts + ga.gy), NT, MVM_SMEM(K, l.G, l.parts), l.e->st>>>(l.w, l.e->A, l.e->d8, l.e->sa, l.y, l.G, l.parts, l.yrows, l.ss, ga);
    else mvm_vec_kernel<K, NT, RPT, PFD, LP, false><<<dim3(nb, l.parts), NT, MVM_SMEM(K, l.G, l.parts), l.e->st>>>(l.w, l.e->A, l.e->d8, l.e->sa, l.y, l.G, l.parts, l.yrows, l.ss, ga);
}
template <int K, int NT, int RPT, int PFD, int LP> const void* fn_vec() { return (const void*) mvm_vec_kernel<K, NT, RPT, PFD, LP, false>; }
template <int K, int NT, int RPT, bool PF> const void* fn_base() { return (const void*) mvm_kernel<K, NT, RPT, PF, false>; }

// ablation: the structure of mvm_vec_kernel (prologue, activation staging unless MODE 1, prefetch ring) with the decode replaced by XORs
template <int NT, int RPT, int PFD, int MODE>
__global__ __launch_bounds__(NT) void abl_kernel(const u32* W, const signed char* A, const float* d8, float* Y, const int G, const int parts, const int yrows) {
    typedef typename VecW<RPT>::T V;
    extern __shared__ __align__(16) u32 sA[];
    const int gmax = (G + parts - 1) / parts;
    float* sds = (float*) (sA + gmax * 32);
    const int tid = threadIdx.x, part = blockIdx.y, rowb = blockIdx.x * NT * RPT;
    const int g0 = (int) ((long long) part * G / parts), g1 = (int) ((long long) (part + 1) * G / parts), Gp = g1 - g0;
    constexpr int U = PFD + 1, VS = CH / RPT;
    const V* Wc = (const V*) (W + (size_t) (rowb / CH) * G * 7 * CH + (rowb % CH)) + tid;
    V wb[U][7];
#define VLOAD(b, g) { const V* p_ = Wc + (size_t) (g) * 7 * VS; _Pragma("unroll") for (int q = 0; q < 7; ++q) wb[b][q] = p_[q * VS]; }
#pragma unroll
    for (int s = 0; s < PFD; ++s) if (g0 + s < g1) VLOAD(s, g0 + s)
    if (MODE == 0) {
        const u32* Au = (const u32*) A;
        for (int i = tid; i < Gp * 32; i += NT) sA[i] = Au[(size_t) g0 * 32 + i];
        for (int i = tid; i < Gp * 4; i += NT) sds[i] = d8[(size_t) g0 * 4 + i];
        __syncthreads();
    }
    u32 acc[RPT];
#pragma unroll
    for (int j = 0; j < RPT; ++j) acc[j] = 0;
    for (int g = g0; g < g1; g += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (g + u < g1) {
                if (g + u + PFD < g1) VLOAD((u + PFD) % U, g + u + PFD)
                const u32 a = MODE == 0 ? sA[(g + u - g0) * 32 + (tid & 31)] : 0u;
#pragma unroll
                for (int j = 0; j < RPT; ++j)
#pragma unroll
                    for (int q = 0; q < 7; ++q) acc[j] = (acc[j] ^ VecW<RPT>::at(wb[u][q], j)) * 3u + a;
            }
        }
    }
#undef VLOAD
#pragma unroll
    for (int j = 0; j < RPT; ++j) Y[(size_t) part * yrows + rowb + RPT * tid + j] = (float) acc[j];
}
template <int NT, int RPT, int PFD, int MODE> void go_abl(Lab& l) {
    abl_kernel<NT, RPT, PFD, MODE><<<dim3(l.yrows / (NT * RPT), l.parts), NT, MVM_SMEM(1, l.G, l.parts), l.e->st>>>(l.w, l.e->A, l.e->d8, l.y, l.G, l.parts, l.yrows);
}
template <int NT, int RPT, int PFD, int MODE> const void* fn_abl() { return (const void*) abl_kernel<NT, RPT, PFD, MODE>; }

struct Variant { std::string name; int K; Go go; const void* fn; };
static std::vector<Variant> variants() {
    std::vector<Variant> v;
#define VB(K, NT, RPT, PF) v.push_back({ "base", K, go_base<K, NT, RPT, PF>, fn_base<K, NT, RPT, PF>() });
    VB(1, 256, 1, true) VB(2, 256, 1, true) VB(4, 128, 4, false) VB(8, 256, 4, false)
// LP: weight load policy (0 plain, 3 no L1 allocation on sm_80+)
#define VV(K, NT, RPT, PFD, LP) v.push_back({ "v" #NT "x" #RPT "p" #PFD "l" #LP, K, go_vec<K, NT, RPT, PFD, LP>, fn_vec<K, NT, RPT, PFD, LP>() });
#define VA(NT, RPT, PFD, MODE) v.push_back({ "abl" #MODE "_" #NT "x" #RPT "p" #PFD, 1, go_abl<NT, RPT, PFD, MODE>, fn_abl<NT, RPT, PFD, MODE>() });
#ifndef LAB_SET
#define LAB_SET 0
#endif
#if LAB_SET == 0
    VV(1, 256, 1, 1, 0) VV(1, 128, 2, 1, 0) VV(1, 64, 4, 1, 0) VV(1, 128, 4, 1, 0) VV(1, 256, 4, 1, 0) VV(1, 64, 4, 2, 0) VV(1, 128, 4, 2, 0) VV(1, 128, 2, 2, 0) VV(1, 64, 4, 3, 0)
    VV(1, 64, 4, 1, 3) VV(1, 128, 2, 1, 3) VV(1, 256, 1, 1, 3)
    VV(2, 256, 1, 1, 0) VV(2, 128, 2, 1, 0) VV(2, 64, 4, 1, 0) VV(2, 128, 4, 1, 0) VV(2, 64, 4, 2, 0)
    VV(4, 128, 4, 0, 0) VV(4, 64, 4, 1, 0) VV(4, 128, 2, 1, 0) VV(4, 128, 4, 1, 0)
    VV(8, 256, 4, 0, 0) VV(8, 128, 4, 0, 0) VV(8, 64, 4, 1, 0)
#endif
#if LAB_SET == 2
    VV(1, 256, 1, 1, 0) VV(1, 256, 1, 1, 3) VV(1, 128, 2, 1, 0) VV(1, 128, 2, 1, 3) VV(1, 128, 2, 2, 0) VV(1, 128, 2, 2, 3) VV(1, 128, 1, 1, 3) VV(1, 64, 4, 1, 3)
    VV(2, 256, 1, 1, 0) VV(2, 256, 1, 1, 3) VV(2, 128, 2, 1, 0) VV(2, 128, 2, 1, 3) VV(2, 128, 4, 1, 3) VV(2, 64, 4, 1, 3)
    VV(4, 128, 4, 0, 0) VV(4, 128, 4, 0, 3) VV(4, 128, 2, 1, 0) VV(4, 128, 2, 1, 3) VV(4, 128, 2, 0, 3)
    VV(8, 128, 4, 0, 0) VV(8, 128, 4, 0, 3) VV(8, 256, 4, 0, 3)
#endif
#if LAB_SET == 1
    VV(1, 256, 1, 1, 0) VV(1, 128, 2, 1, 0) VV(1, 256, 1, 2, 0) VV(1, 128, 1, 1, 0) VV(1, 512, 1, 1, 0) VV(1, 256, 2, 1, 0)
    VA(256, 1, 1, 0) VA(256, 1, 1, 1) VA(128, 2, 1, 0) VA(256, 1, 2, 0) VA(256, 1, 3, 1) VA(64, 4, 1, 0) VA(128, 4, 2, 1)
#endif
    return v;
}

static uint64_t fnv(const float* p, size_t n) { uint64_t h = 1469598103934665603ull; const u32* u = (const u32*) p; for (size_t i = 0; i < n; ++i) { h ^= u[i]; h *= 1099511628211ull; } return h; }
static std::vector<std::string> split(const std::string& s) { std::vector<std::string> r; size_t a = 0; while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) r.push_back(s.substr(a, b - a)); a = b + 1; } return r; }

int main(int argc, char** argv) {
    std::string shapes_s = "A_dn,A_at,B,C,D,LM", ks_s = "1,2", vars_s = "", parts_s = "";
    int reps = 3; bool iso = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("shapes=", 0) == 0) shapes_s = a.substr(7); else if (a.rfind("K=", 0) == 0) ks_s = a.substr(2);
        else if (a.rfind("variants=", 0) == 0) vars_s = a.substr(9); else if (a.rfind("reps=", 0) == 0) reps = atoi(a.c_str() + 5);
        else if (a.rfind("parts=", 0) == 0) parts_s = a.substr(6); else if (a == "iso") iso = true;
    }
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    Engine* e = new Engine();
    e->n_sm = pr.multiProcessorCount; CK(cudaStreamCreate(&e->st));
    const size_t l2 = pr.l2CacheSize;
    printf("GPU %s  SMs %d  L2 %.0f MB  clock %d MHz  mem %d MHz x %d bit\n", pr.name, pr.multiProcessorCount, l2 / 1048576.0, pr.clockRate / 1000, pr.memoryClockRate / 1000, pr.memoryBusWidth);
    CK((cudaMalloc)((void**) &e->A, (size_t) 8 * (D_FF / 128) * 128)); CK((cudaMalloc)((void**) &e->d8, (size_t) 8 * (D_FF / 128) * 16)); CK((cudaMalloc)((void**) &e->sa, (size_t) 8 * (D_FF / 128) * 16));
    const size_t ycap = (size_t) 8 << 20; float* ybuf; CK((cudaMalloc)((void**) &ybuf, ycap * 4));
    ssq_t* ssd; CK((cudaMalloc)((void**) &ssd, 8 * sizeof(ssq_t)));
    { std::vector<ssq_t> h(8); for (int k = 0; k < 8; ++k) h[k] = (ssq_t) ((double) D_MODEL * (0.5 + 0.1 * k) * 65536.0); CK(cudaMemcpy(ssd, h.data(), 8 * sizeof(ssq_t), cudaMemcpyHostToDevice)); }
    // fused gate inputs (DeltaNet A matrix, K <= 2)
    GateArgs gate{}; {
        float *x, *nw, *go; half *wb, *wa;
        CK((cudaMalloc)((void**) &x, 8 * D_MODEL * 4)); CK((cudaMalloc)((void**) &nw, D_MODEL * 4)); CK((cudaMalloc)((void**) &go, 8 * GATE96 * 4));
        CK((cudaMalloc)((void**) &wb, 48 * D_MODEL * 2)); CK((cudaMalloc)((void**) &wa, 48 * D_MODEL * 2));
        std::vector<float> hx(8 * D_MODEL); std::vector<half> hw(48 * D_MODEL); srand(5);
        for (auto& v : hx) v = (rand() % 2001 - 1000) / 1000.0f;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nw, hx.data(), D_MODEL * 4, cudaMemcpyHostToDevice));
        for (auto& v : hw) v = __float2half((rand() % 2001 - 1000) / 20000.0f);
        CK(cudaMemcpy(wb, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(wa, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        gate.x = x; gate.nw = nw; gate.wb = wb; gate.wa = wa; gate.out = go;
    }
    std::vector<Variant> all = variants();
    std::vector<std::string> want = split(vars_s);
    for (auto& v : all) {
        if (!want.empty() && std::find(want.begin(), want.end(), v.name) == want.end()) continue;
        cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, v.fn));
        printf("kernel %-16s K=%d  regs %3d  local %3d B\n", v.name.c_str(), v.K, fa.numRegs, (int) fa.localSizeBytes);
    }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    char* flush = nullptr; const size_t flush_b = 2 * l2; if (iso) CK((cudaMalloc)((void**) &flush, flush_b));
    // global read ceiling: one kernel over 1 GB (or 8 x L2), after ~2 s of reads so that the clocks have settled
    double ceil_gbs = 0; {
        const size_t n = std::max((size_t) 1 << 30, 8 * l2) / 16; uint4* b; CK((cudaMalloc)((void**) &b, n * 16)); CK(cudaMemset(b, 1, n * 16));
        { const auto t0 = std::chrono::steady_clock::now(); while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0) { for (int i = 0; i < 8; ++i) read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>(b, n, (u32*) ybuf); CK(cudaStreamSynchronize(e->st)); } }
        float best = 1e9;
        for (int r = 0; r < 6; ++r) { CK(cudaEventRecord(e0, e->st)); read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>(b, n, (u32*) ybuf); CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) best = std::min(best, ms); }
        ceil_gbs = n * 16 / (best * 1e-3) / 1e9; CK(cudaFree(b));
        printf("read ceiling (one kernel, %.0f MB): %.0f GB/s\n", n * 16 / 1e6, ceil_gbs);
    }
    struct Shape { const char* name; int rows, cols, count; bool ss, gate; };
    const Shape S[] = { { "A_dn", 16384, 5120, 48, true, true }, { "A_at", 14336, 5120, 16, true, false }, { "B", 5120, 6144, 64, false, false },
                        { "C", 34816, 5120, 64, true, false }, { "D", 5120, 17408, 64, false, false }, { "LM", 248320, 5120, 1, true, false } };
    std::map<std::string, double> step_us;                       // variant|K -> sum of count x us over the measured shapes
    std::map<std::string, int> step_n;
    int nshapes = 0;
    const std::vector<std::string> shapes = split(shapes_s);
    for (const Shape& sh : S) {
        if (std::find(shapes.begin(), shapes.end(), std::string(sh.name)) == shapes.end()) continue;
        ++nshapes;
        Mvm m; m.rows = sh.rows; m.cols = sh.cols; m.chunks = (sh.rows + CH - 1) / CH; m.parts = e->narrow_parts(m.chunks, sh.cols / 128); m.yrows = m.chunks * CH;
        const int G = sh.cols / 128;
        const size_t words = (size_t) m.chunks * G * 7 * CH, bytes = words * 4;
        const double real_bytes = (double) sh.rows * G * 28;
        const int NC = (int) std::max<size_t>(2, std::min<size_t>((4 * l2 + bytes - 1) / bytes, ((size_t) 1600 << 20) / bytes));
        std::vector<u32*> W(NC);
        for (int c = 0; c < NC; ++c) { CK((cudaMalloc)((void**) &W[c], bytes)); lab_fill_w<<<1024, 256, 0, e->st>>>(W[c], words, 1234u + c); }
        CK(cudaStreamSynchronize(e->st));
        const int N = std::max(NC, 40 / NC * NC);
        // streaming read of the same copies (one kernel per copy), the reference for this size
        double rd_us; {
            const size_t n = bytes / 16;
            std::vector<float> t;
            for (int r = 0; r < reps + 1; ++r) {
                CK(cudaEventRecord(e0, e->st)); for (int i = 0; i < N; ++i) read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>((const uint4*) W[i % NC], n, (u32*) ybuf);
                CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) t.push_back(ms * 1e3f / N);
            }
            std::sort(t.begin(), t.end()); rd_us = t[t.size() / 2];
        }
        printf("\n== %s: %d x %d (G %d), %.2f MB, x%d per token, %d copies; streaming read %.2f us = %.0f GB/s (%.1f%% of ceiling)\n", sh.name, sh.rows, sh.cols, G,
               real_bytes / 1e6, sh.count, NC, rd_us, real_bytes / rd_us / 1e3, 100.0 * real_bytes / rd_us / 1e3 / ceil_gbs);
        for (const std::string& ks : split(ks_s)) {
            const int K = atoi(ks.c_str());
            {   // activation records of K random vectors
                std::vector<float> src((size_t) K * sh.cols), sg(sh.cols); srand(99 + K);
                for (auto& v : src) { const float u = (rand() % 20001 - 10000) / 10000.0f; v = u * u * u; }
                for (auto& v : sg) v = rand() & 1 ? 1.0f : -1.0f;
                float *d, *s; CK((cudaMalloc)((void**) &d, src.size() * 4)); CK((cudaMalloc)((void**) &s, sg.size() * 4));
                CK(cudaMemcpy(d, src.data(), src.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(s, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice));
                e->prep(3, d, sh.cols, sh.cols, 0, 0, s, nullptr, 0, nullptr, K); CK(cudaStreamSynchronize(e->st)); CK(cudaFree(d)); CK(cudaFree(s));
            }
            std::vector<int> plist; for (auto& x : split(parts_s)) if (atoi(x.c_str()) <= G) plist.push_back(atoi(x.c_str()));
            if (plist.empty()) plist.push_back(e->eff_parts(m, K));
            for (const int parts : plist) {
                if ((size_t) K * parts * m.yrows > ycap) { printf("  K=%d: ybuf too small\n", K); continue; }
                printf("  K=%d parts %d (%d blocks of 256 rows):\n", K, parts, m.yrows / 256 * parts);
                uint64_t ref = 0; bool have_ref = false;
                const size_t yn = (size_t) K * parts * m.yrows;
                std::vector<float> yh(yn);
                std::vector<const Variant*> sel; std::vector<Lab> labs; std::vector<uint64_t> hs;
                for (auto& v : all) {
                    if (v.K != K) continue;
                    if (!want.empty() && std::find(want.begin(), want.end(), v.name) == want.end()) continue;
                    Lab l{ e, W[0], ybuf, K, G, parts, m.yrows, sh.ss ? ssd : nullptr, (sh.gate && K <= 2 && v.name.rfind("abl", 0) != 0) ? gate : GateArgs{} };
                    CK(cudaMemset(ybuf, 0xFF, yn * 4)); if (l.ga.out) CK(cudaMemset((void*) l.ga.out, 0xFF, 8 * GATE96 * 4));
                    v.go(l); CK(cudaGetLastError()); CK(cudaStreamSynchronize(e->st));
                    CK(cudaMemcpy(yh.data(), ybuf, yn * 4, cudaMemcpyDeviceToHost));
                    uint64_t h = fnv(yh.data(), yn);
                    if (l.ga.out) { std::vector<float> gh(K * GATE96); CK(cudaMemcpy(gh.data(), l.ga.out, gh.size() * 4, cudaMemcpyDeviceToHost)); h ^= fnv(gh.data(), gh.size()) * 31; }
                    if (!have_ref) { ref = h; have_ref = true; }
                    sel.push_back(&v); labs.push_back(l); hs.push_back(h);
                }
                // timing rounds: every variant once per round (N launches over the copies), so that clock drift is shared
                std::vector<std::vector<float>> tt(sel.size());
                for (int r = 0; r < reps + 1; ++r)
                    for (size_t vi = 0; vi < sel.size(); ++vi) {
                        Lab& l = labs[vi];
                        CK(cudaEventRecord(e0, e->st)); for (int i = 0; i < N; ++i) { l.w = W[i % NC]; sel[vi]->go(l); }
                        CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) tt[vi].push_back(ms * 1e3f / N);
                    }
                CK(cudaGetLastError());
                for (size_t vi = 0; vi < sel.size(); ++vi) {
                    const Variant& v = *sel[vi]; Lab& l = labs[vi]; const uint64_t h = hs[vi];
                    std::vector<float>& t = tt[vi];
                    std::sort(t.begin(), t.end()); const double us = t[t.size() / 2];
                    double iso_us = 0;
                    if (iso) {
                        std::vector<float> ti;
                        for (int r = 0; r < 21; ++r) {
                            CK(cudaMemsetAsync(flush, r, flush_b, e->st)); l.w = W[r % NC];
                            CK(cudaEventRecord(e0, e->st)); v.go(l); CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1));
                            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) ti.push_back(ms * 1e3f);
                        }
                        std::sort(ti.begin(), ti.end()); iso_us = ti[ti.size() / 2];
                    }
                    printf("    %-16s %8.2f us  %6.0f GB/s  %5.1f%% of ceiling  %5.1f%% of read  %-9s", v.name.c_str(), us, real_bytes / us / 1e3, 100.0 * real_bytes / us / 1e3 / ceil_gbs,
                           100.0 * rd_us / us, v.name.rfind("abl", 0) == 0 ? "" : (h == ref ? "bit-exact" : "DIFFERENT"));
                    if (iso) printf("  isolated %.2f us", iso_us);
                    printf("\n");
                    const std::string key = v.name + "|" + std::to_string(K) + (plist.size() > 1 ? "|p" + std::to_string(parts) : "");
                    step_us[key] += sh.count * us; step_n[key]++;
                }
            }
        }
        for (auto* p : W) CK(cudaFree(p));
    }
    printf("\nsum over the measured shapes (count x time per token):\n");
    for (auto& kv : step_us) if (step_n[kv.first] == nshapes) printf("  %-20s %8.3f ms\n", kv.first.c_str(), kv.second / 1e3);
    return 0;
}

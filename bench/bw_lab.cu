// DRAM read ceiling of the card, and what kernel boundaries of a decode step cost on a pure streaming read.
// 1. one kernel streaming a 4 GB buffer: blocks per SM x threads x independent 16-byte loads per thread, plain / no-L1 loads; best wins
// 2. the K=1 decode step's matrix sequence (64 layers of A, B, C, D, then the lm head, the engine's byte counts) as read kernels in a
//    CUDA graph: alone, and with n tiny dependent kernels between matrices (the small kernels of a step), so the per-boundary cost shows
// nvcc -O3 -arch=sm_86 -o bw_lab bench/bw_lab.cu && ./bw_lab
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
typedef unsigned u32;

template <int U, int NC>
__global__ void rd(const uint4* __restrict__ w, size_t n, u32* out) {
    const size_t st = (size_t) gridDim.x * blockDim.x;
    u32 a = 0;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * st < n; i += U * st) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (NC) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(w + i + u * st));
            else v[u] = w[i + u * st];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) a += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n; i += st) { const uint4 v = w[i]; a += v.x ^ v.y; }
    if (a == 0x12345678u) out[0] = a;
}
// the narrow matmul's load pattern without the decode: block of 128 threads x 2 rows (uint2), column partition of groups, PFD 1.
// LAYOUT 0: the engine's [chunk][G][7][1024 rows] (a block reads 1 KB of each 4 KB word row); 1: [chunk][4 row blocks][G][7][256 rows]
// (a block's partition is one contiguous run of 7 KB groups)
template <int LAYOUT>
__global__ __launch_bounds__(128) void pat(const u32* __restrict__ W, int G, int parts, u32* out) {
    const int tid = threadIdx.x, rowb = blockIdx.x * 256, part = blockIdx.y;
    const int g0 = part * G / parts, g1 = (part + 1) * G / parts;
    const size_t cb = (size_t) (rowb / 1024) * G * 7 * 1024;
    const uint2* base = LAYOUT == 0 ? (const uint2*) (W + cb + (rowb % 1024)) + tid : (const uint2*) (W + cb + (size_t) ((rowb % 1024) / 256) * G * 7 * 256) + tid;
    const int VS = LAYOUT == 0 ? 512 : 128;                   // uint2 stride of a weight word row
    uint2 wb[2][7]; u32 a = 0;
    auto ld = [&](int b, int g) {
#pragma unroll
        for (int q = 0; q < 7; ++q) { const uint2* p = base + (size_t) (g * 7 + q) * VS; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(wb[b][q].x), "=r"(wb[b][q].y) : "l"(p)); }
    };
    if (g0 < g1) ld(0, g0);
    for (int g = g0; g < g1; g += 2) {
        if (g + 1 < g1) ld(1, g + 1);
#pragma unroll
        for (int q = 0; q < 7; ++q) a += wb[0][q].x ^ wb[0][q].y;
        if (g + 1 < g1) {
            if (g + 2 < g1) ld(0, g + 2);
#pragma unroll
            for (int q = 0; q < 7; ++q) a += wb[1][q].x ^ wb[1][q].y;
        }
    }
    if (a == 0x12345678u) out[0] = a;
}
// a tiny dependent kernel: 'blocks' blocks, one L2 read + write of a few floats (like the small kernels of a step, minus their work)
__global__ void tiny(float* x) { const int i = blockIdx.x * blockDim.x + threadIdx.x; x[i] = x[i] * 1.0001f + 1.0f; }

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const int nsm = p.multiProcessorCount;
    printf("device %s sm_%d%d SMs %d L2 %d MB bus %d bit mem clock %d MHz -> theoretical %.0f GB/s\n", p.name, p.major, p.minor, nsm,
           p.l2CacheSize >> 20, p.memoryBusWidth, p.memoryClockRate / 1000, 2.0 * p.memoryClockRate * 1e3 * p.memoryBusWidth / 8 / 1e9);
    const size_t bytes = (size_t) 4 << 30, n = bytes / 16;
    uint4* w; CK(cudaMalloc(&w, bytes)); CK(cudaMemset(w, 1, bytes));
    u32* out; CK(cudaMalloc(&out, 4096 * 4)); float* fx; CK(cudaMalloc(&fx, 1 << 20)); CK(cudaMemset(fx, 0, 1 << 20));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto fn, int reps) { float best = 1e9; for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(e0, s)); fn(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms); } return best; };
    double gbest = 0; int bb = 0, bt = 0, bu = 0, bnc = 0;
    for (int nc = 0; nc < 2; ++nc) for (int bps : { 1, 2, 4, 8, 16 }) for (int nt : { 256, 512, 1024 }) for (int U : { 1, 2, 4, 8 }) {
        if (bps * nt > 2048) continue;
        const int grid = nsm * bps;
        auto fn = [&] {
#define GO(U_, NC_) rd<U_, NC_><<<grid, nt, 0, s>>>(w, n, out)
            if (nc) { if (U == 1) GO(1, 1); else if (U == 2) GO(2, 1); else if (U == 4) GO(4, 1); else GO(8, 1); }
            else { if (U == 1) GO(1, 0); else if (U == 2) GO(2, 0); else if (U == 4) GO(4, 0); else GO(8, 0); }
        };
        const double gb = bytes / (timeit(fn, 3) * 1e-3) / 1e9;
        if (gb > gbest) { gbest = gb; bb = bps; bt = nt; bu = U; bnc = nc; }
    }
    printf("streaming read ceiling: %.1f GB/s (blocks/SM %d, threads %d, loads in flight %d, %s)\n", gbest, bb, bt, bu, bnc ? "nc no-L1" : "plain");
    // the K=1 step's matrices (bytes = chunks x 1024 rows x groups x 28 bytes)
    auto mb = [](int rows, int cols) { return (size_t) ((rows + 1023) / 1024) * 1024 * (cols / 128) * 28; };
    std::vector<size_t> seq; size_t tot = 0;
    for (int l = 0; l < 64; ++l) {
        const bool at = (l + 1) % 4 == 0;
        seq.push_back(at ? mb(14336, 5120) : mb(16384, 5120)); seq.push_back(mb(5120, 6144)); seq.push_back(mb(34816, 5120)); seq.push_back(mb(5120, 17408));
    }
    seq.push_back(mb(248320, 5120));
    for (auto b : seq) tot += b;
    printf("step matrices: %zu kernels, %.3f GB\n", seq.size(), tot / 1e9);
    std::vector<size_t> off(seq.size()); { size_t o = 0; for (size_t i = 0; i < seq.size(); ++i) { off[i] = o % (bytes - seq[i]); o += seq[i]; } }
    for (int ntiny : { 0, 1, 2, 3, 6 }) for (int tb : { 1, 40, 160 }) {
        if (ntiny == 0 && tb != 1) continue;
        cudaGraph_t g; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (size_t i = 0; i < seq.size(); ++i) {
            const int grid = nsm * bb;
            const uint4* base = w + off[i] / 16; const size_t m = seq[i] / 16;
            if (bnc) { if (bu == 8) rd<8, 1><<<grid, bt, 0, s>>>(base, m, out); else if (bu == 4) rd<4, 1><<<grid, bt, 0, s>>>(base, m, out); else rd<2, 1><<<grid, bt, 0, s>>>(base, m, out); }
            else { if (bu == 8) rd<8, 0><<<grid, bt, 0, s>>>(base, m, out); else if (bu == 4) rd<4, 0><<<grid, bt, 0, s>>>(base, m, out); else rd<2, 0><<<grid, bt, 0, s>>>(base, m, out); }
            for (int t = 0; t < (i % 4 == 0 ? ntiny : (ntiny + 1) / 2); ++t) tiny<<<tb, 256, 0, s>>>(fx);   // ~1.5 ntiny per matrix
        }
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ex, g, 0));
        const float ms = timeit([&] { CK(cudaGraphLaunch(ex, s)); }, 5);
        int nk = 0; for (size_t i = 0; i < seq.size(); ++i) nk += (i % 4 == 0 ? ntiny : (ntiny + 1) / 2);
        printf("step sequence: %3d tiny kernels (%3d blocks): %.3f ms = %.1f GB/s = %.1f tok/s%s\n", nk, tb, ms, tot / (ms * 1e-3) / 1e9, 1e3 / ms,
               ntiny ? "" : "  (matrices only)");
        CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
    }
    // the step's matrices with the narrow matmul's load pattern (engine's partitions for this SM count), both layouts
    {
        struct M { int rows, cols; size_t off; };
        std::vector<M> ms; size_t o = 0;
        for (int l = 0; l < 64; ++l) {
            const bool at = (l + 1) % 4 == 0;
            const int rc[4][2] = { { at ? 14336 : 16384, 5120 }, { 5120, 6144 }, { 34816, 5120 }, { 5120, 17408 } };
            for (auto& r : rc) { const size_t b = mb(r[0], r[1]); if (o + b > bytes) o = 0; ms.push_back({ r[0], r[1], o }); o += (b + 4095) & ~(size_t) 4095; }
        }
        auto parts_of = [&](int rows, int cols) { const int ch = (rows + 1023) / 1024, G = cols / 128; if (ch > 100) return 1; int want = (3 * nsm / 4 + ch - 1) / ch; return std::min(G, std::max(want, (G + 19) / 20)); };
        for (int lay = 0; lay < 3; ++lay) {
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (auto& m : ms) {
                const int G = m.cols / 128, P = parts_of(m.rows, m.cols); const dim3 grid((m.rows + 1023) / 1024 * 4, P);
                const u32* base = (const u32*) w + m.off / 4;
                if (lay == 2) rd<4, 1><<<nsm * bb, bt, 0, s>>>((const uint4*) base, mb(m.rows, m.cols) / 16, out); else if (lay) pat<1><<<grid, 128, 0, s>>>(base, G, P, out); else pat<0><<<grid, 128, 0, s>>>(base, G, P, out);
            }
            CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ex, g, 0));
            const float ms_ = timeit([&] { CK(cudaGraphLaunch(ex, s)); }, 5);
            size_t tb = 0; for (auto& m : ms) tb += mb(m.rows, m.cols);
            printf("matmul load pattern, 256 layer matrices (no head), layout %s: %.3f ms = %.1f GB/s\n", lay == 2 ? "plain streaming read          " : (lay ? "blocked [chunk][4][G][7][256]" : "engine  [chunk][G][7][1024] "), ms_, tb / (ms_ * 1e-3) / 1e9);
            CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
        }
    }
    // one kernel per matrix size class, isolated (cold: offset rotates through 4 GB)
    const char* nm[5] = { "A", "B", "C", "D", "head" };
    const size_t cls[5] = { mb(16384, 5120), mb(5120, 6144), mb(34816, 5120), mb(5120, 17408), mb(248320, 5120) };
    for (int c = 0; c < 5; ++c) {
        const size_t m = cls[c] / 16; size_t o = 0; float tsum = 0; int nr = 20;
        for (int r = 0; r < nr; ++r) {
            o = (o + cls[c] * 7 + 4096) % (bytes - cls[c]); o &= ~(size_t) 255;
            const uint4* base = w + o / 16;
            tsum += timeit([&] { rd<4, 1><<<nsm * bb, bt, 0, s>>>(base, m, out); }, 1);
        }
        printf("isolated %-4s %7.2f MB: %.2f us = %.1f GB/s (event-timed, includes launch)\n", nm[c], cls[c] / 1e6, tsum / nr * 1e3, cls[c] / (tsum / nr * 1e-3) / 1e9);
    }
    return 0;
}

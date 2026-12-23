// tritrun: a CUDA decode engine for PTQ1_0 (ternary, group-128) Bonsai 2.5 27B.
//
// Matrix-vector products: each 128-weight block is decoded once per row (multiply-by-3 digit steps on
// bytes held in 16-bit lanes), and every digit word is dotted with the int8 activations of 1..K tokens
// (dp4a).  Activations are quantised per 32 elements, as in the reference fork, so the in-group sums are
// exact integers.  K tokens share one read of the weights, which is what makes MTP verification cheap on
// bandwidth-bound cards.  Recurrent state (conv + gated delta net) is double-buffered so a rejected draft
// rolls back by replaying recorded inputs instead of storing per-token snapshots.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <chrono>
#include <map>
#include <type_traits>
#include "batch_plan.hpp"
#include "gguf.hpp"
#ifndef _WIN32
#include <cuda.h>
#include <dlfcn.h>
#endif

typedef uint32_t u32;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(_e)); abort(); } } while (0)

static const int CH = 1024;            // rows per chunk
#ifndef PARTS_Q
#define PARTS_Q 3                      // column partitions x chunks per SM, in quarters (fewer partial sums for the next kernel to add)
#endif
#ifndef PS_SPLIT
#define PS_SPLIT 16                    // narrow steps: from this many column partitions, a residual's partial results are summed by a kernel of their own
#endif
#ifndef MVM_TRIG
#define MVM_TRIG 1                     // where a narrow matmul lets its successor launch: 0 at the start, 1 after its main loop
#endif
static const int KREC = 8;             // tokens per step that can be rolled back
static const int KMAX = 128;         // tokens per step (prefill width)
static const int KLOG = 8;           // tokens per step whose logits are evaluated (wider steps: the last token only)
static const int KHOST = 4;          // tokens per step whose logits can be copied to the host by tr_eval (wider steps: the last token only)
static const int D_MODEL = 5120, D_INNER = 6144, D_FF = 17408;
static const int QKV = 10240, GATE96 = 96;

// ---------------------------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o, 32);
    return v;
}
typedef unsigned long long ssq_t;                // sums of squares in 2^-16 fixed point: order-independent atomic accumulation
__device__ __forceinline__ float ssq_rms_inv(const ssq_t v, const int n) {
    // correctly rounded: with --use_fast_math, 1/sqrtf compiles to different instruction sequences in different kernels on
    // sm_120, which broke bit-identity between the fused (K <= 2) and separate (K = 4, 8) gate paths
    return __frsqrt_rn((float) v * (1.0f / 65536.0f / n) + 1e-6f);
}
// programmatic dependent launch (sm_90+).  A kernel of a narrow step lets its successor launch at once (pdl_launch), so the
// successor's blocks become resident while it runs, and waits for its predecessor (pdl_wait) before its first access to data that
// earlier kernels of the step write or read; until then it may only read constant data (weights).  Without the launch attribute,
// or before sm_90, both are no-ops.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// element (0..127) read by trit n of byte b of a 128-weight block (PTQ1_0 packing order)
__device__ __forceinline__ int trit_elem(int b, int n) {
    if (b < 16) return b + 16 * n;
    if (b < 24) return 80 + (b - 16) + 8 * n;
    return 120 + (b - 24) + 2 * n;
}

// ---------------------------------------------------------------------------------------------
// prep: elementwise source -> signs -> Hadamard(1024) -> per-group int8 quantisation
// mode 0: norm        x[k][i] += partial sums of the previous matrix (if any), sum of squares -> ssq (if given), v = x * w.
//                     The RMS factor is a scalar, so it is applied to the matmul output instead (see mvm_kernel): no extra kernel
// mode 1: swiglu      v = silu(gate) * up, read from the mvm partials
// mode 2: gdn output  per-head RMS norm of x, silu(z) gate from the mvm partials, tiled heads permuted to grouped order
// mode 3: plain       K x n vector
// ---------------------------------------------------------------------------------------------
// y[p0 * stride], y[(p0 + 1) * stride], ...: n partial results summed in order, requested 8 at a time so their latencies overlap.
// grp (1, 2, 4 or 8): partials of a matrix with fold grp that its matmul left unfolded (see mvm_vec_body): each run of grp partials
// is summed first (u = y0, u += y1, ...), then added to the total, so the result is the one of the folded partials
template <int GRP = 1>
__device__ __forceinline__ float part_sum(const float* y, const int n, const int stride) {
    float t = 0;
    for (int p = 0; p < n; p += 8) {
        float b[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) b[q] = p + q < n ? y[(size_t) (p + q) * stride] : 0.0f;
#pragma unroll
        for (int g = 0; g < 8; g += GRP) if (p + g < n) {
            float u = b[g];
#pragma unroll
            for (int r = 1; r < GRP; ++r) if (p + g + r < n) u += b[g + r];
            t += u;
        }
    }
    return t;
}
// part_sum of N elements at once: all their loads of a batch of 8 partitions are in flight together (the sums are added in the
// same order as part_sum, so results are bit-identical).  Cards with many SMs use many partitions, where this matters.
#ifndef PS_BATCH
#define PS_BATCH 8
#endif
template <int N, int GRP = 1, int B = PS_BATCH>
__device__ __forceinline__ void part_sum_n(const float* const (&y)[N], const int n, const int stride, float (&t)[N]) {
    static_assert(B % 8 == 0, "runs of up to 8 partials stay inside a batch");
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = 0;
    for (int p = 0; p < n; p += B) {
        float b[N][B];
#pragma unroll
        for (int q = 0; q < B; ++q)
#pragma unroll
            for (int i = 0; i < N; ++i) b[i][q] = p + q < n ? y[i][(size_t) (p + q) * stride] : 0.0f;
#pragma unroll
        for (int i = 0; i < N; ++i)
#pragma unroll
            for (int g = 0; g < B; g += GRP) if (p + g < n) {
                float u = b[i][g];
#pragma unroll
                for (int r = 1; r < GRP; ++r) if (p + g + r < n) u += b[i][g + r];
                t[i] += u;
            }
    }
}

static const int F_MAGIC_I = 0x4B400000;                        // 1.5 * 2^23 as float: adding an integer to the bits adds it to the value
#define F_MAGIC_F 12582912.0f
struct PrepArgs {
    float* src; ssq_t* ssq; const float* w; const float* signs;
    const float* yp; int parts; int yrows; int upoff;
    int n; int G; int wide;                 // wide: 1 = layout of mvm_wide_kernel, 2 = narrow layout with its scales (one per group)
    signed char* A; float* d8; int* sa;     // A [k][G][128] int8 planes, d8 [k][G][4] sub-block scales, sa [k][G][4] sub-block sums
                                            // wide: A in the layout of mvm_wide_kernel (d8, sa unused)
    const float* apart; const float2* aml; const float* agate; const int* aposd; int asp, asmax, ak;   // mode 4: split attention
};

// byte position inside the 128-byte activation record of one group: words permuted to match the trit decode order
__device__ __forceinline__ int plane_slot(int e) {
    if (e < 80) {                                   // 5 steps x 16 elements: word n*4+j, byte lane perm {0,2,1,3}
        const int n = e >> 4, j = (e & 15) >> 2, l = e & 3;
        const int lane = l == 1 ? 2 : (l == 2 ? 1 : l);
        return (n * 4 + j) * 4 + lane;
    }
    if (e < 120) {                                  // 5 steps x 8 elements
        const int n = (e - 80) >> 3, r = (e - 80) & 7, j = r >> 2, l = r & 3;
        const int lane = l == 1 ? 2 : (l == 2 ? 1 : l);
        return (20 + n * 2 + j) * 4 + lane;
    }
    return 30 * 4 + (e - 120);                      // last 8 elements in natural order (words 30, 31)
}

template <int GRP>                                              // GRP: see part_sum
__global__ __launch_bounds__(256) void prep_kernel(const PrepArgs a, const int mode) {
    __shared__ float s[1024];
    const int k = blockIdx.y, seg = blockIdx.x, tid = threadIdx.x;
    const int base = seg * 1024;
    float sg[4], wn[4];                                         // constants, read before waiting for the predecessor
#pragma unroll
    for (int i = 0; i < 4; ++i) { sg[i] = a.signs[base + tid + 256 * i]; wn[i] = mode == 0 ? a.w[base + tid + 256 * i] : 0.0f; }
    pdl_launch();
    pdl_wait();
    float v[4];                                                 // elements tid + 256 i
    if (mode == 0) {
        float acc = 0, t[4];
        {
            const float* yk = a.yp + (size_t) k * a.parts * a.yrows + base + tid;
            const float* const ys[4] = { yk, yk + 256, yk + 512, yk + 768 };
            part_sum_n<4, GRP>(ys, a.parts, a.yrows, t);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = base + tid + 256 * i;
            const float x = a.src[(size_t) k * a.n + e] + t[i];
            if (a.parts) a.src[(size_t) k * a.n + e] = x;
            acc += x * x;
            v[i] = x * wn[i];
        }
        if (a.ssq) {
            acc = warp_sum(acc);
            if ((tid & 31) == 0) atomicAdd(a.ssq + k, (ssq_t) llrint((double) acc * 65536.0));
        }
    } else if (mode == 1 && a.upoff < 0) {                     // wide steps: silu(gate) * up already formed by mvm_wide_kernel ([k][n])
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = a.yp[(size_t) k * a.n + base + tid + 256 * i];
    } else if (mode == 1) {
        const float* yk = a.yp + (size_t) k * a.parts * a.yrows + base + tid, *yu = yk + a.upoff;
        const float* const ys[8] = { yk, yk + 256, yk + 512, yk + 768, yu, yu + 256, yu + 512, yu + 768 };
        float t[8];
        part_sum_n<8, GRP>(ys, a.parts, a.yrows, t);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = silu_f(t[i]) * t[4 + i];
    } else if (mode == 2) {
        float z[4];
        {
            const float* ys[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = seg * 8 + 2 * i + (tid >> 7), h = q / 3 + 16 * (q % 3);
                ys[i] = a.yp + (size_t) k * a.parts * a.yrows + QKV + h * 128 + (tid & 127);
            }
            part_sum_n<4, GRP>(ys, a.parts, a.yrows, z);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = seg * 8 + 2 * i + (tid >> 7), h = q / 3 + 16 * (q % 3);
            v[i] = a.src[(size_t) k * a.n + h * 128 + (tid & 127)];
            const float ss = warp_sum(v[i] * v[i]);
            if ((tid & 31) == 0) s[i * 8 + (tid >> 5)] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float* ps = s + i * 8 + (tid >> 7) * 4;
            const float irms = 1.0f / sqrtf((ps[0] + ps[1] + ps[2] + ps[3]) / 128.0f + 1e-6f);
            v[i] = silu_f(z[i]) * (v[i] * irms * a.w[tid & 127]);
        }
        __syncthreads();
    } else if (mode == 4) {                                     // attention output: the splits of attn_split_kernel combined in order, times the gate
        // ak == 0 selects independent rows with inclusive, zero-based positions.
        const int S = (a.ak ? *a.aposd + a.ak - 1 : a.aposd[k]) / a.asp + 1;    // splits that hold positions of the step
        const size_t r0 = ((size_t) k * 24 + seg * 4) * a.asmax;  // 4 heads of 256 per segment, handled together
        float M[4] = { -1e30f, -1e30f, -1e30f, -1e30f }, l[4] = { 0, 0, 0, 0 }, o[4] = { 0, 0, 0, 0 };
#pragma unroll 4
        for (int q = 0; q < S; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i) M[i] = fmaxf(M[i], a.aml[r0 + i * a.asmax + q].x);
#pragma unroll 4
        for (int q = 0; q < S; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const size_t r = r0 + i * a.asmax + q;
                const float2 st = a.aml[r];
                const float wq = expf(st.x - M[i]);
                l[i] += st.y * wq; o[i] += a.apart[r * 256 + tid] * wq;
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = o[i] / l[i] * a.agate[(size_t) k * D_INNER + (seg * 4 + i) * 256 + tid];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = a.src[(size_t) k * a.n + base + tid + 256 * i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= sg[i];
    // radix-4 Hadamard, high address bits first, so every thread ends with 4 consecutive elements
#define HAD4(v) { const float a0_ = v[0] + v[1], a1_ = v[0] - v[1], a2_ = v[2] + v[3], a3_ = v[2] - v[3]; v[0] = a0_ + a2_; v[1] = a1_ + a3_; v[2] = a0_ - a2_; v[3] = a1_ - a3_; }
    HAD4(v)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[tid + 256 * i] = v[i];
    __syncthreads();
#pragma unroll
    for (int sh = 6; sh >= 0; sh -= 2) {
        const int b = ((tid >> sh) << (sh + 2)) | (tid & ((1 << sh) - 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s[b + (i << sh)];
        HAD4(v)
        if (sh) {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[b + (i << sh)] = v[i];
            __syncthreads();
        }
    }
    // elements 4 tid .. 4 tid + 3; 8 threads share one 32-element quantisation block
    float m = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] *= 0.03125f; m = fmaxf(m, fabsf(v[i])); }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if (a.wide) {                                               // wide steps: one scale per 128-element group (the warp's elements)
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
    }
    int q[4], sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { q[i] = m > 0 ? (int) lrintf(v[i] * (127.0f / m)) : 0; sum += q[i]; }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    const int gg = base / 128 + (tid >> 5), el = (tid & 31) * 4;
    const int q1 = el < 120 ? q[2] : q[1], q2 = el < 120 ? q[1] : q[2];
    int wd = plane_slot(el) >> 2;
    const u32 word = (q[0] & 255) | ((q1 & 255) << 8) | ((q2 & 255) << 16) | ((u32) q[3] << 24);
    if (a.wide == 1) {                                          // the group's block of mvm_wide_kernel: copied verbatim into shared memory
        u32* gb = (u32*) a.A + (size_t) gg * KMAX * 35;
        if (el < 80) {                                          // records [sub-block][token][k & 3][k >> 2]
            wd = (wd >> 3) * 8 + (wd & 3) * 2 + ((wd >> 2) & 1);
            gb[((wd >> 3) * KMAX + k) * 8 + (wd & 7)] = word;
        } else {                                                // elements 80.. in the order of wide_decode: two pairs of two
            int tg, j, hf, ls;                                  // (lane tig, sub-block, first / second word, byte pair)
            if (el < 120) { const int n = (el - 80) >> 3; tg = ((el - 80) & 7) >> 1; j = n < 2 ? 2 : 3; hf = n < 2 || n == 4; ls = n < 4 ? n & 1 : 0; }
            else { tg = (el - 120) >> 1; j = 3; hf = 1; ls = 1; }
            unsigned short* gh = (unsigned short*) gb;
#pragma unroll
            for (int p = 0; p < 2; ++p) gh[(((j * KMAX + k) * 8 + (tg + p) * 2 + hf) << 1) + ls] = (unsigned short) ((q[2 * p] & 255) | ((q[2 * p + 1] & 255) << 8));
        }
        const int gsum = sum + __shfl_xor_sync(0xFFFFFFFFu, sum, 8), gs = gsum + __shfl_xor_sync(0xFFFFFFFFu, gsum, 16);
        if ((tid & 31) == 0) {                                  // token pairs: accumulator starts 1.5 * 2^23 - (sum of the group's
            u32* pr = gb + 32 * KMAX + (k >> 1) * 4 + (k & 1);  // values) as bits { c(t0), c(t1), c(t0), c(t1) }, then scales { d(t0), d(t1) }
            pr[0] = pr[2] = (u32) (F_MAGIC_I - gs);
            gb[34 * KMAX + k] = __float_as_uint(m / 127.0f);
        }
    } else {
        ((u32*) a.A)[(size_t) (k * a.G + gg) * 32 + wd] = word;
    }
    if (a.wide != 1 && (tid & 7) == 0) {                        // (wide 2: narrow records with the group scales of wide steps; tests)
        a.d8[(size_t) (k * a.G + gg) * 4 + (el >> 5)] = m / 127.0f;
        a.sa[(size_t) (k * a.G + gg) * 4 + (el >> 5)] = sum;
    }
}

// ---------------------------------------------------------------------------------------------
// ternary matrix-vector product: decode the trits once per row, then one integer dot per token.
// W layout: [chunk][G][7 words][1024 rows] (the raw 28-byte PTQ1_0 block as 7 little-endian words).
// Digit step: multiply by 3 on bytes held in 16-bit lanes; the resulting digit word has byte order
// (b0, b2, b1, b3), and prep stores the activation planes in the same order.
// Y layout: [token k][part][yrows]
// ---------------------------------------------------------------------------------------------
#define DIGIT_STEP(lo, hi, D) { const u32 t1_ = (lo) * 3u, t2_ = (hi) * 3u; (lo) = t1_ & 0x00FF00FFu; (hi) = t2_ & 0x00FF00FFu; D = __byte_perm(t1_, t2_, 0x7531); }

// F32 beta / alpha gate projections (96 rows) of the same normalised input, evaluated by extra blocks of the mvm launch
struct GateArgs { const float* x; const float* nw; const half* wb; const half* wa; float* out; int gy; };   // gy: extra block rows (0 = none)

// ss: sums of squares of the input vectors (null = no RMS norm); the factor 1/rms is applied to the result
#define MVM_SMEM(K, G, parts) ((size_t) (K) * (((G) + (parts) - 1) / (parts)) * 160)
template <int K, int NT, int RPT, bool PF, bool GT>
__global__ __launch_bounds__(NT, 1) void mvm_kernel(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                    const int G, const int parts, const int yrows, const ssq_t* ss, const GateArgs ga) {
    // activation records of this block's groups, 16-byte aligned so the 4 words of a digit step come from one 128-bit load
    // the shared memory is sized by the launch (MVM_SMEM), so that small partitions let more blocks live on one SM
    extern __shared__ __align__(16) u32 sA[];
    const int gmax = (G + parts - 1) / parts;
    float* sds = (float*) (sA + K * gmax * 32);
    int* sss = (int*) (sds + K * gmax * 4);
    const int tid = threadIdx.x, rowb = blockIdx.x * NT * RPT;
    float ir[K];
    if (MVM_TRIG == 0) pdl_launch();
    if (GT && (int) blockIdx.y < ga.gy) {                             // gate block: one row, 256 threads
        const int row = blockIdx.y * gridDim.x + blockIdx.x;
        if (row >= GATE96 || tid >= 256) return;
        const half* Wg = row < 48 ? ga.wb + (size_t) row * D_MODEL : ga.wa + (size_t) (row - 48) * D_MODEL;
        constexpr int NE = D_MODEL / 256;                       // as gate_kernel: elements tid + 256 j, added in order of j
        float wv[NE], nv[NE];
#pragma unroll
        for (int j = 0; j < NE; ++j) { wv[j] = __half2float(Wg[tid + 256 * j]); nv[j] = ga.nw[tid + 256 * j]; }   // constants
        pdl_wait();
#pragma unroll
        for (int k = 0; k < K; ++k) ir[k] = ssq_rms_inv(ss[k], D_MODEL);
        float acc[K];
#pragma unroll
        for (int t = 0; t < K; ++t) {
            float xs[NE];
#pragma unroll
            for (int j = 0; j < NE; ++j) xs[j] = ga.x[(size_t) t * D_MODEL + tid + 256 * j];
            acc[t] = 0;
#pragma unroll
            for (int j = 0; j < NE; ++j) acc[t] += wv[j] * (xs[j] * ir[t] * nv[j]);
        }
#pragma unroll
        for (int t = 0; t < K; ++t) { const float a = warp_sum(acc[t]); if ((tid & 31) == 0) sds[t * 8 + (tid >> 5)] = a; }
        __syncthreads();
        if (tid < K) { float t = 0; for (int i = 0; i < 8; ++i) t += sds[tid * 8 + i]; ga.out[tid * GATE96 + row] = t; }
        if (MVM_TRIG) pdl_launch();
        return;
    }
    const int part = blockIdx.y - (GT ? ga.gy : 0);
    const int g0 = (int) ((long long) part * G / parts), g1 = (int) ((long long) (part + 1) * G / parts);
    const int Gp = g1 - g0;
    // the first weights are requested before the activations are copied, so the two latencies overlap
    const u32* Wc = W + (size_t) (rowb / CH) * G * 7 * CH + (rowb % CH);
    u32 wn[RPT][7];
#define LOADW(g) { const u32* Wg = Wc + (size_t) (g) * 7 * CH; _Pragma("unroll") for (int j = 0; j < RPT; ++j) _Pragma("unroll") for (int q = 0; q < 7; ++q) wn[j][q] = Wg[q * CH + tid + j * NT]; }
    if (PF) LOADW(g0)
    pdl_wait();
#pragma unroll
    for (int k = 0; k < K; ++k) ir[k] = ss ? ssq_rms_inv(ss[k], D_MODEL) : 1.0f;
    const u32* Au = (const u32*) A;
    for (int i = tid; i < K * Gp * 32; i += NT) {
        const int k = i / (Gp * 32), r = i - k * Gp * 32;
        sA[i] = Au[(size_t) (k * G + g0) * 32 + r];
    }
    for (int i = tid; i < K * Gp * 4; i += NT) {
        const int k = i / (Gp * 4), r = i - k * Gp * 4;
        sds[i] = d8[(size_t) (k * G + g0) * 4 + r];
        sss[i] = sa[(size_t) (k * G + g0) * 4 + r];
    }
    __syncthreads();

    float acc[RPT][K];
#pragma unroll
    for (int j = 0; j < RPT; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) acc[j][k] = 0.0f;
    for (int g = g0; g < g1; ++g) {
        u32 w[RPT][7];
        if (!PF) LOADW(g)
#pragma unroll
        for (int j = 0; j < RPT; ++j)
#pragma unroll
            for (int q = 0; q < 7; ++q) w[j][q] = wn[j][q];
        if (PF && g + 1 < g1) LOADW(g + 1)
        const int gi = g - g0;
        float ds[K][4]; int ss[K][4];
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
            for (int q = 0; q < 4; ++q) { ds[k][q] = sds[(k * Gp + gi) * 4 + q]; ss[k][q] = sss[(k * Gp + gi) * 4 + q]; }

        int isum[RPT][K][4];
#pragma unroll
        for (int j = 0; j < RPT; ++j)
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
                for (int q = 0; q < 4; ++q) isum[j][k][q] = 0;
        u32 lo[RPT][4], hi[RPT][4], l2[RPT][2], h2[RPT][2];
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { lo[j][q] = w[j][q] & 0x00FF00FFu; hi[j][q] = (w[j][q] >> 8) & 0x00FF00FFu; }
#pragma unroll
            for (int q = 0; q < 2; ++q) { l2[j][q] = w[j][4 + q] & 0x00FF00FFu; h2[j][q] = (w[j][4 + q] >> 8) & 0x00FF00FFu; }
        }
        // bytes 0..15: 5 digit steps of 16 elements; one 128-bit activation load per token and step
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            uint4 a4[K];
#pragma unroll
            for (int k = 0; k < K; ++k) a4[k] = ((const uint4*) sA)[(k * Gp + gi) * 8 + n];
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    u32 D; DIGIT_STEP(lo[j][q], hi[j][q], D)
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        const u32 aw = q == 0 ? a4[k].x : (q == 1 ? a4[k].y : (q == 2 ? a4[k].z : a4[k].w));
                        isum[j][k][n >> 1] = __dp4a((int) D, (int) aw, isum[j][k][n >> 1]);
                    }
                }
            }
        }
        // bytes 16..23: 5 digit steps of 8 elements; 64-bit loads
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            const int sb = n < 2 ? 2 : 3;
            uint2 a2[K];
#pragma unroll
            for (int k = 0; k < K; ++k) a2[k] = ((const uint2*) sA)[(k * Gp + gi) * 16 + 10 + n];
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    u32 D; DIGIT_STEP(l2[j][q], h2[j][q], D)
#pragma unroll
                    for (int k = 0; k < K; ++k) isum[j][k][sb] = __dp4a((int) D, (int) (q == 0 ? a2[k].x : a2[k].y), isum[j][k][sb]);
                }
            }
        }
        // bytes 24, 25: 4 digits each -> elements 120 + 2n, 121 + 2n (words 30, 31)
        uint2 a3[K];
#pragma unroll
        for (int k = 0; k < K; ++k) a3[k] = ((const uint2*) sA)[(k * Gp + gi) * 16 + 15];
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            u32 v = (w[j][6] & 0xFFu) | ((w[j][6] & 0xFF00u) << 8);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const u32 t = v * 3u;
                const int d24 = (t >> 8) & 3, d25 = (t >> 24) & 3;
                v = t & 0x00FF00FFu;
                const int sh = 8 * ((2 * n) & 3);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    const u32 aw = (n >> 1) == 0 ? a3[k].x : a3[k].y;
                    const int a0 = (int) (signed char) (aw >> sh), a1 = (int) (signed char) (aw >> (sh + 8));
                    isum[j][k][3] += d24 * a0 + d25 * a1;
                }
            }
            const float dh = __half2float(__ushort_as_half((unsigned short) (w[j][6] >> 16)));
#pragma unroll
            for (int k = 0; k < K; ++k) {
                float f = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) f += ds[k][q] * (float) (isum[j][k][q] - ss[k][q]);
                acc[j][k] += dh * f;
            }
        }
    }
    if (MVM_TRIG) pdl_launch();
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
        for (int j = 0; j < RPT; ++j)
            Y[(size_t) (k * parts + part) * yrows + rowb + tid + j * NT] = acc[j][k] * ir[k];
}

// ---------------------------------------------------------------------------------------------
// narrow matmul with vector loads (same weight layout, same results as mvm_kernel): thread t owns the RPT consecutive rows
// rowb + RPT t ..., so one RPT-word load fetches a weight word of all its rows (a warp request moves RPT x 128 contiguous bytes) and
// each activation read from shared memory serves RPT rows.  PFD groups are requested ahead of the one being decoded.
// The integer sums start at (1.5 * 2^23 - sub-block sum) as float bits, so int -> float is one exact FADD instead of a conversion,
// and the last two bytes of a block are decoded into two digit words like the others (one dp4a each instead of byte extracts).
// The per-group float combination is mvm_kernel's, in the same order, so every output is bit-identical.
// ---------------------------------------------------------------------------------------------
template <int RPT> struct VecW;
template <> struct VecW<1> { typedef u32 T; __device__ static __forceinline__ u32 at(const u32& v, int) { return v; } };
template <> struct VecW<2> { typedef uint2 T; __device__ static __forceinline__ u32 at(const uint2& v, int j) { return j ? v.y : v.x; } };
template <> struct VecW<4> { typedef uint4 T; __device__ static __forceinline__ u32 at(const uint4& v, int j) { return j == 0 ? v.x : (j == 1 ? v.y : (j == 2 ? v.z : v.w)); } };
// weight loads: LP 0 plain, 3 no L1 allocation (sm_80+; plain on sm_75).  The weights are read once per step; on whole decode
// steps of an A10 not allocating them in L1 is worth ~1% at K = 1 and 2.5% at K = 4 (no difference on the RTX 5090).
#ifndef MVM_LP
#define MVM_LP 3
#endif
template <int LP> __device__ __forceinline__ u32 ldw(const u32* p) {
#if __CUDA_ARCH__ >= 800
    if (LP == 3) { u32 r; asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
#endif
    return *p;
}
template <int LP> __device__ __forceinline__ uint2 ldw(const uint2* p) {
#if __CUDA_ARCH__ >= 800
    if (LP == 3) { uint2 r; asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
#endif
    return *p;
}
template <int LP> __device__ __forceinline__ uint4 ldw(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    if (LP == 3) { uint4 r; asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
#endif
    return *p;
}

// one gate row (beta / alpha projection) per block, reduced exactly as by gate_kernel's 256 threads: virtual thread v = tid + NT h
// sums elements v, v + 256, ...; then warp sums and the 8 warp partials in order
template <int K, int NT>
__device__ __forceinline__ void gate_block(const ssq_t* ss, const GateArgs& ga, float* red, const int tid) {
    constexpr int VT = NT >= 256 ? 1 : 256 / NT;
    const int row = blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= GATE96 || tid >= 256) return;
    pdl_wait();
    float ir[K];
#pragma unroll
    for (int k = 0; k < K; ++k) ir[k] = ssq_rms_inv(ss[k], D_MODEL);
    const half* Wg = row < 48 ? ga.wb + (size_t) row * D_MODEL : ga.wa + (size_t) (row - 48) * D_MODEL;
    float acc[VT][K];
#pragma unroll
    for (int h = 0; h < VT; ++h) {
#pragma unroll
        for (int t = 0; t < K; ++t) acc[h][t] = 0;
#pragma unroll                                                  // all loads of the 20 products in flight at once (the weights are cold)
        for (int e = tid + h * NT; e < D_MODEL; e += 256) {
            const float w = __half2float(Wg[e]), nwe = ga.nw[e];
#pragma unroll
            for (int t = 0; t < K; ++t) acc[h][t] += w * (ga.x[(size_t) t * D_MODEL + e] * ir[t] * nwe);
        }
    }
#pragma unroll
    for (int h = 0; h < VT; ++h)
#pragma unroll
        for (int t = 0; t < K; ++t) { const float a = warp_sum(acc[h][t]); if ((tid & 31) == 0) red[t * 8 + ((tid + h * NT) >> 5)] = a; }
    __syncthreads();
    if (tid < K) { float t = 0; for (int i = 0; i < 8; ++i) t += red[tid * 8 + i]; ga.out[tid * GATE96 + row] = t; }
    if (MVM_TRIG) pdl_launch();
}

// digit word n of a weight word held as two registers of 16-bit lanes (bytes 0, 2 and 1, 3), in the byte order (b0, b2, b1, b3).
// DEC 0: per step multiply by 3, take the high bytes, mask them off (DIGIT_STEP).
// DEC 1: no masks: with H_n = floor(b 3^n / 256) the digit is d_n = H_(n+1) - 3 H_n, and b 3^5 < 2^16, so the lanes never overflow;
//        on the packed bytes Hb_(n+1) - 3 Hb_n (mod 2^32) is exactly the packed digits, since each lies in 0..2.  One instruction
//        less per step but more live registers: it pays where the dot products dominate (K >= 4).
template <int DEC> __device__ __forceinline__ u32 dstep(u32& lo, u32& hi, u32& hp, const int n) {
    u32 D;
    if (DEC == 1) { lo *= 3u; hi *= 3u; const u32 h = __byte_perm(lo, hi, 0x7531); D = n ? h - 3u * hp : h; hp = h; }
    else DIGIT_STEP(lo, hi, D)
    return D;
}
#ifndef MVM_DEC_K
#define MVM_DEC_K 4                    // smallest token count that uses DEC 1
#endif
// dot products of one 128-weight group of RPT rows with K activation records (shared memory, record gi of Gp per token)
template <int K, int RPT, typename V>
__device__ __forceinline__ void group_dot(const V (&w)[7], const u32* sA, const float* sds, const int* sss, const int Gp, const int gi, float (&acc)[RPT][K]) {
    float4 ds[K]; int isum[RPT][K][4];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        ds[k] = *(const float4*) (sds + (k * Gp + gi) * 4);
        const int4 s4 = *(const int4*) (sss + (k * Gp + gi) * 4);
        const int b0 = F_MAGIC_I - s4.x, b1 = F_MAGIC_I - s4.y, b2 = F_MAGIC_I - s4.z, b3 = F_MAGIC_I - s4.w;
#pragma unroll
        for (int j = 0; j < RPT; ++j) { isum[j][k][0] = b0; isum[j][k][1] = b1; isum[j][k][2] = b2; isum[j][k][3] = b3; }
    }
    u32 lo[RPT][4], hi[RPT][4], l2[RPT][2], h2[RPT][2], hp[RPT][4], hp2[RPT][2];
    (void) hp; (void) hp2;
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) { const u32 x = VecW<RPT>::at(w[q], j); lo[j][q] = x & 0x00FF00FFu; hi[j][q] = __byte_perm(x, 0, 0x4341); }
#pragma unroll
        for (int q = 0; q < 2; ++q) { const u32 x = VecW<RPT>::at(w[4 + q], j); l2[j][q] = x & 0x00FF00FFu; h2[j][q] = __byte_perm(x, 0, 0x4341); }
    }
    // bytes 0..15: 5 digit steps of 16 elements; one 128-bit activation load per token and step
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        uint4 a4[K];
#pragma unroll
        for (int k = 0; k < K; ++k) a4[k] = ((const uint4*) sA)[(k * Gp + gi) * 8 + n];
#pragma unroll
        for (int j = 0; j < RPT; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u32 D = dstep<K >= MVM_DEC_K>(lo[j][q], hi[j][q], hp[j][q], n);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    const u32 aw = q == 0 ? a4[k].x : (q == 1 ? a4[k].y : (q == 2 ? a4[k].z : a4[k].w));
                    isum[j][k][n >> 1] = __dp4a((int) D, (int) aw, isum[j][k][n >> 1]);
                }
            }
    }
    // bytes 16..23: 5 digit steps of 8 elements
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        const int sb = n < 2 ? 2 : 3;
        uint2 a2[K];
#pragma unroll
        for (int k = 0; k < K; ++k) a2[k] = ((const uint2*) sA)[(k * Gp + gi) * 16 + 10 + n];
#pragma unroll
        for (int j = 0; j < RPT; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const u32 D = dstep<K >= MVM_DEC_K>(l2[j][q], h2[j][q], hp2[j][q], n);
#pragma unroll
                for (int k = 0; k < K; ++k) isum[j][k][sb] = __dp4a((int) D, (int) (q == 0 ? a2[k].x : a2[k].y), isum[j][k][sb]);
            }
    }
    // bytes 24, 25 (16-bit lanes): digit words (b24 d0, b25 d0, b24 d1, b25 d1) and (.. d2 .., .. d3 ..) = elements 120..127 in order
    uint2 a3[K];
#pragma unroll
    for (int k = 0; k < K; ++k) a3[k] = ((const uint2*) sA)[(k * Gp + gi) * 16 + 15];
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
        const u32 x6 = VecW<RPT>::at(w[6], j);
        u32 v = __byte_perm(x6, 0, 0x4140);
        const u32 t0 = v * 3u; v = t0 & 0x00FF00FFu; const u32 t1 = v * 3u; v = t1 & 0x00FF00FFu; const u32 t2 = v * 3u; v = t2 & 0x00FF00FFu; const u32 t3 = v * 3u;
        const u32 D0 = __byte_perm(t0, t1, 0x7531), D1 = __byte_perm(t2, t3, 0x7531);
#pragma unroll
        for (int k = 0; k < K; ++k) isum[j][k][3] = __dp4a((int) D1, (int) a3[k].y, __dp4a((int) D0, (int) a3[k].x, isum[j][k][3]));
        const float dh = __half2float(__ushort_as_half((unsigned short) (x6 >> 16)));
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const float dq[4] = { ds[k].x, ds[k].y, ds[k].z, ds[k].w };
            float f = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) f += dq[q] * (__int_as_float(isum[j][k][q]) - F_MAGIC_F);
            acc[j][k] += dh * f;
        }
    }
}

// (no minimum block count in the launch bounds: with one, ptxas assumes a single block per SM and spends up to twice the registers)
// fold F: the block's threads are F slices of NT / F threads (whole warps); slice s computes column partition q F + s (q = blockIdx.y)
// of the block's rows exactly as a block of its own would (sequential over the partition's groups), and the block writes the sum of
// its F partition results, added in partition order (fold_sum), as partial q: the next kernel reads ceil(parts / F) partials.
// The tensor-core kernel folds the same partitions in the same order, so steps of 1..8 tokens stay bit-identical.
template <int K, int NT, int RPT, int PFD, int LP, bool GT, int F>
__device__ __forceinline__ void mvm_vec_body(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                             const int G, const int parts, const int yrows, const ssq_t* ss, const GateArgs& ga) {
    typedef typename VecW<RPT>::T V;
    extern __shared__ __align__(16) u32 sA[];
    const int tid = threadIdx.x;
    if (MVM_TRIG == 0) pdl_launch();
    if (GT && (int) blockIdx.y < ga.gy) { gate_block<K, NT>(ss, ga, (float*) sA, tid); return; }
    constexpr int NS = NT / F;                                       // slice size, this thread's slice and index in it
    static_assert(NS % 32 == 0, "fold slices are whole warps");
    // F = 1 before sm_90 with fewer than 256 threads: the code of an unfolded kernel (the general form costs registers there: 4-token
    // steps 4% slower on the A10); otherwise the general form, which measured faster on the RTX 5090 even unfolded (whole steps of
    // 1 token -2.8%, 2 tokens -0.4%, same results)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool PLAIN = false;
#else
    constexpr bool PLAIN = F == 1 && NT < 256;
#endif
    const int s = PLAIN ? 0 : tid / NS, lt = PLAIN ? tid : tid - s * NS;
    const int q = blockIdx.y - (GT ? ga.gy : 0), rowb = blockIdx.x * NS * RPT;
    const int pq = min(parts, (q + 1) * F), part = q * F + s;      // partitions of the block end at pq
    int g0, g1, gb0, Gb;                                           // groups of this slice's partition, of the block's partitions
                                                                   // (32-bit: partitions x groups < 2^15)
    if constexpr (PLAIN) {
        g0 = part * G / parts; g1 = (part + 1) * G / parts; gb0 = g0; Gb = g1 - g0;
    } else {
        gb0 = q * F * G / parts; const int gb1 = pq * G / parts; Gb = gb1 - gb0;
        g0 = part < pq ? part * G / parts : gb1; g1 = part < pq ? (part + 1) * G / parts : gb1;
    }
    float* sds = (float*) (sA + K * Gb * 32);
    int* sss = (int*) (sds + K * Gb * 4);
    constexpr int U = PFD + 1, VS = CH / RPT;                        // register buffers, vector stride of a weight word
    const V* Wc = (const V*) (W + (size_t) (rowb / CH) * G * 7 * CH + (rowb % CH)) + lt;
    V wb[U][7];
#define VLOAD(b, g) { const V* p_ = Wc + (size_t) (g) * 7 * VS; _Pragma("unroll") for (int q_ = 0; q_ < 7; ++q_) wb[b][q_] = ldw<LP>(p_ + q_ * VS); }
    // the first weights are requested before the activations are copied, so the two latencies overlap (and, with programmatic
    // dependent launch, before the previous kernel has finished: weights do not depend on it, the activations, ss and Y do)
#pragma unroll
    for (int u = 0; u < PFD; ++u) if (g0 + u < g1) VLOAD(u, g0 + u)
    pdl_wait();
    float ir[K];
#pragma unroll
    for (int k = 0; k < K; ++k) ir[k] = ss ? ssq_rms_inv(ss[k], D_MODEL) : 1.0f;
    const u32* Au = (const u32*) A;
    for (int i = tid; i < K * Gb * 32; i += NT) {
        const int k = i / (Gb * 32), r = i - k * Gb * 32;
        sA[i] = Au[(size_t) (k * G + gb0) * 32 + r];
    }
    for (int i = tid; i < K * Gb * 4; i += NT) {
        const int k = i / (Gb * 4), r = i - k * Gb * 4;
        sds[i] = d8[(size_t) (k * G + gb0) * 4 + r];
        sss[i] = sa[(size_t) (k * G + gb0) * 4 + r];
    }
    __syncthreads();
    float acc[RPT][K];
#pragma unroll
    for (int j = 0; j < RPT; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) acc[j][k] = 0.0f;
    for (int g = g0; g < g1; g += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (g + u < g1) {
                if (g + u + PFD < g1) VLOAD((u + PFD) % U, g + u + PFD)
                group_dot<K, RPT>(wb[u], sA, sds, sss, Gb, g + u - gb0, acc);
            }
        }
    }
#undef VLOAD
    if (MVM_TRIG) pdl_launch();                                    // the successor may launch while the results are stored
    const int nq = (parts + F - 1) / F;
    float o[RPT][K];
#pragma unroll
    for (int j = 0; j < RPT; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) o[j][k] = __fmul_rn(acc[j][k], ir[k]);
    if constexpr (F > 1) {                                         // fold: slices 1.. hand their results to slice 0 ([slice][k][row])
        __syncthreads();                                           // the activation records have been read
        float* red = (float*) sA;
        if (s > 0 && part < pq) {
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
                for (int j = 0; j < RPT; ++j) red[((s - 1) * K + k) * NS * RPT + lt * RPT + j] = o[j][k];
        }
        __syncthreads();
        if (s > 0) return;
        for (int t = 1; t < pq - q * F; ++t)
#pragma unroll
            for (int k = 0; k < K; ++k)
#pragma unroll
                for (int j = 0; j < RPT; ++j) o[j][k] = __fadd_rn(o[j][k], red[((t - 1) * K + k) * NS * RPT + lt * RPT + j]);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float* yk = Y + (size_t) (k * nq + q) * yrows + rowb + RPT * lt;
        if (RPT == 4) *(float4*) yk = make_float4(o[0][k], o[RPT > 1 ? 1 : 0][k], o[RPT > 2 ? 2 : 0][k], o[RPT > 3 ? 3 : 0][k]);
        else if (RPT == 2) *(float2*) yk = make_float2(o[0][k], o[RPT > 1 ? 1 : 0][k]);
        else yk[0] = o[0][k];
    }
}
// shared memory of a narrow dp4a matmul launch: the activation records of F partitions, and the fold's exchange of results
static size_t mvm_smem(int K, int G, int parts, int F, int NT, int RPT) {
    const size_t a = (size_t) K * F * ((G + parts - 1) / parts) * 160, r = F > 1 ? (size_t) (F - 1) * K * (NT / F) * RPT * 4 : 0;
    return std::max(a, r);
}
template <int K, int NT, int RPT, int PFD, int LP, bool GT, int F>
__global__ __launch_bounds__(NT) void mvm_vec_kernel(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                     const int G, const int parts, const int yrows, const ssq_t* ss, const GateArgs ga) {
    mvm_vec_body<K, NT, RPT, PFD, LP, GT, F>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
}
// the same with a minimum of MB blocks per SM (caps the registers at 64K / (NT MB))
template <int K, int NT, int RPT, int PFD, int LP, bool GT, int MB, int F>
__global__ __launch_bounds__(NT, MB) void mvm_vec_kernel_mb(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                            const int G, const int parts, const int yrows, const ssq_t* ss, const GateArgs ga) {
    mvm_vec_body<K, NT, RPT, PFD, LP, GT, F>(W, A, d8, sa, Y, G, parts, yrows, ss, ga);
}

// narrow matmul configuration per token count: threads per block, rows per thread, groups prefetched (overridable at build time,
// e.g. -DMVM_K1_NT=256); K = 1 on GPUs with many SMs uses MVM_K1_BIG
#ifdef MVM_K1_NT
#define MVM_K1_BIG MVM_K1_NT, MVM_K1_RPT, MVM_K1_PFD
#else
#define MVM_K1_NT 128
#define MVM_K1_RPT 2
#define MVM_K1_PFD 1
#define MVM_K1_BIG 256, 1, 1
#endif
#ifndef MVM_K2_NT
#define MVM_K2_NT 128
#define MVM_K2_RPT 2
#define MVM_K2_PFD 1
#endif
#ifndef MVM_K4_NT
#define MVM_K4_NT 128
#define MVM_K4_RPT 2
#define MVM_K4_PFD 1
#endif
#ifndef MVM_K8_NT
#define MVM_K8_NT 128
#define MVM_K8_RPT 4
#define MVM_K8_PFD 0
#endif

#ifdef MVM_ABL
// ablation: the structure of mvm_vec_kernel (prologue, activation staging unless MODE 1, prefetch ring) with the decode replaced by XORs
template <int NT, int RPT, int PFD, int MODE = 0>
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
#endif

// ---------------------------------------------------------------------------------------------
// wide steps (prefill): a warp owns RF 16-row fragments and TF x 8 tokens of the step, and decodes the trits of its rows straight into
// the A fragments of INT8 mma (m16n8k32), so a decoded weight serves all of the warp's tokens without a round trip through shared memory.
// Per 128-column group, the activation records and scales and (sm_80+) the raw weights of the block's rows are staged in shared memory
// by cp.async, WIDE_NSTAGE groups ahead; sm_75 stages the activations through registers and loads the weights into registers.
// Per row, lane (gid, tig) of a fragment (rows gid and gid + 8) decodes raw word tig (bytes 4 tig .. 4 tig + 3), bytes 16 + 2 tig,
// 17 + 2 tig and step tig of bytes 24, 25 (each byte once per row); its k-slots of the four 32-element sub-blocks are
//   sub-block 0: steps 0, 1 of word tig                 sub-block 1: steps 2, 3 of word tig
//   sub-block 2: step 4 of word tig, steps 0, 1 of its two bytes
//   sub-block 3: steps 2, 3 of its two bytes, then step 4 of them and step tig of bytes 24, 25,
// which is the order of prep's wide records ([sub-block][tig]{first, second word}).  The digits stay unsigned (0, 1, 2).  Wide steps
// quantise the activations with one scale per token and 128-element group (narrow steps: per 32), so the four sub-blocks of a group
// accumulate in the mma's int32 accumulator, which starts at 1.5 * 2^23 - (the sum of the token's values in the group, from prep):
// read as a float it is 1.5 * 2^23 + sum (digit - 1) a (at most 16256 in magnitude), fma(F, d, -1.5 * 2^23 d) its product with the
// row scale (one rounding), and one more FMA applies the token's scale: two FMAs per accumulator and group instead of eight.  Shared
// memory delivers 128 bytes per clock and SM, so per product the warp loads only the activation fragment (and per group the token
// scales and accumulator starts).
// Wide activation layout (prep, wide): per group a block of KMAX x 140 bytes (35 KMAX / 4 pieces of 16 bytes):
//   records [sub-block][KMAX tokens][32 bytes] | [KMAX / 2 token pairs] { c(t0), c(t1), c(t0), c(t1) } | scales [KMAX tokens]
// ---------------------------------------------------------------------------------------------
#ifndef WIDE_RF
#define WIDE_RF 2                                               // 16-row fragments per warp
#endif
#ifndef WIDE_MINB
#define WIDE_MINB 1                                             // blocks per SM (launch bounds)
#endif
#ifndef WIDE_ABL
#define WIDE_ABL 0                                              // kernel lab ablations (bench/wide_lab.py); 0 in the engine
#endif
#ifndef WIDE_FP
#define WIDE_FP 1                                               // 16-row fragments decoded per pass (sm_80+)
#endif
#ifndef WIDE_TP
#define WIDE_TP 1                                               // token fragments whose mma chains are interleaved
#endif
#ifndef WIDE_NSTAGE
#define WIDE_NSTAGE 3                                           // shared-memory stages (sm_80+; sm_75 uses 2)
#endif
static const int WIDE_GB = 35 * KMAX / 4;                       // 16-byte pieces of a group's activation block
#ifndef WIDE_NWX
#define WIDE_NWX 1                                              // warps per block = NW x WIDE_NWX
#endif
#define WIDE_ROWS(NW) ((NW) * WIDE_NWX * WIDE_RF * 16)          // rows per block of NW (x WIDE_NWX) warps (7 or 8: whichever fills the SMs better)
#define WIDE_RP(R) ((R) + 8)                                    // row stride of a stage's raw weights (32-bit words; conflict-free reads)
// dynamic shared memory: stages of TOK tokens x 140 bytes (+ the raw weights of R rows on sm_80+)
static inline size_t wide_smem(int TOK, int R, int cc) { return cc >= 8 ? (size_t) WIDE_NSTAGE * (TOK * 140 + 7 * WIDE_RP(R) * 4) : (size_t) 2 * TOK * 140; }

__device__ __forceinline__ void mma_acc(int (&D)[4], const u32 (&Af)[4], const u32 b0, const u32 b1) {     // D += A B
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3]) : "r"(Af[0]), "r"(Af[1]), "r"(Af[2]), "r"(Af[3]), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[0]), "+r"(D[1]) : "r"(Af[0]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[2]), "+r"(D[3]) : "r"(Af[1]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[0]), "+r"(D[1]) : "r"(Af[2]), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[2]), "+r"(D[3]) : "r"(Af[3]), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_c(int (&D)[4], const u32 (&Af)[4], const u32 b0, const u32 b1, const uint4 c) {   // D = A B + C
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(D[0]), "=r"(D[1]), "=r"(D[2]), "=r"(D[3]) : "r"(Af[0]), "r"(Af[1]), "r"(Af[2]), "r"(Af[3]), "r"(b0), "r"(b1), "r"(c.x), "r"(c.y), "r"(c.z), "r"(c.w));
#else                                                           // the same fragment as four m8n8k16
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(D[0]), "=r"(D[1]) : "r"(Af[0]), "r"(b0), "r"(c.x), "r"(c.y));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(D[2]), "=r"(D[3]) : "r"(Af[1]), "r"(b0), "r"(c.z), "r"(c.w));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[0]), "+r"(D[1]) : "r"(Af[2]), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[2]), "+r"(D[3]) : "r"(Af[3]), "r"(b1));
#endif
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32) __cvta_generic_to_shared(s)), "l"(g));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

// one row of a lane: the first (X) and second (Y) digit word of each sub-block, and the group scale
__device__ __forceinline__ void wide_decode(const u32 wt, const u32 w45, const u32 w6, const bool up, const bool odd, u32 (&X)[4], u32 (&Y)[4], float& d) {
    u32 lo = wt & 0x00FF00FFu, hi = (wt >> 8) & 0x00FF00FFu;
    DIGIT_STEP(lo, hi, X[0]) DIGIT_STEP(lo, hi, Y[0]) DIGIT_STEP(lo, hi, X[1]) DIGIT_STEP(lo, hi, Y[1])
    X[2] = __byte_perm(lo * 3u, hi * 3u, 0x7531);
    // bytes 16 + 2 tig, 17 + 2 tig (elements 80 + 2 tig + 8 n, + 1) in 16-bit lanes: five steps
    u32 v = __byte_perm(w45, 0u, odd ? 0x4342 : 0x4140);
    const u32 p0 = v * 3u; v = p0 & 0x00FF00FFu; const u32 p1 = v * 3u; v = p1 & 0x00FF00FFu; const u32 p2 = v * 3u; v = p2 & 0x00FF00FFu;
    const u32 p3 = v * 3u; v = p3 & 0x00FF00FFu; const u32 p4 = v * 3u;
    // bytes 24, 25 (elements 120 + 2 s, + 1 at step s): step tig
    u32 x = __byte_perm(w6, 0u, 0x4140);
    const u32 s0 = x * 3u; x = s0 & 0x00FF00FFu; const u32 s1 = x * 3u; x = s1 & 0x00FF00FFu; const u32 s2 = x * 3u; x = s2 & 0x00FF00FFu; const u32 s3 = x * 3u;
    const u32 sw = up ? (odd ? s3 : s2) : (odd ? s1 : s0);
    Y[2] = __byte_perm(p0, p1, 0x7531); X[3] = __byte_perm(p2, p3, 0x7531); Y[3] = __byte_perm(p4, sw, 0x7531);
    d = __half2float(__ushort_as_half((unsigned short) (w6 >> 16)));
}

// TF token fragments per warp, NW warps: a block owns WIDE_ROWS(NW) rows (which may straddle weight chunks) and TF * 8 tokens
template <int TF, int NW>
// glu > 0 (one partition): the block's first half of rows are gate rows, the second half the up rows glu rows further, and the block
// writes silu(gate) * up to Y [token][glu] (the input of the down projection) instead of both
__global__ __launch_bounds__(NW * WIDE_NWX * 32, WIDE_MINB) void mvm_wide_kernel(const u32* W, const uint4* A, float* Y,
                                                                     const int G, const int yrows, const int K, const ssq_t* ss, const int parts,
                                                                     const int glu = 0) {
    constexpr int RF = WIDE_RF, NT = NW * WIDE_NWX * 32, R = WIDE_ROWS(NW), TOK = TF * 8, ACT = TOK * 8, PA = ACT + TOK / 2 + TOK / 4;
    constexpr int RP = WIDE_RP(R), PW = 7 * R / 4;
#if __CUDA_ARCH__ >= 800
    constexpr int FP = WIDE_FP < RF ? WIDE_FP : RF;             // fragments per decode pass
#else
    constexpr int FP = RF;                                      // sm_75 loads the next group's weights after decoding all of them
#endif
    constexpr int TP = TF % WIDE_TP == 0 ? WIDE_TP : 1;         // token fragments per batch of mma chains
#if __CUDA_ARCH__ >= 800
    constexpr int NS = WIDE_NSTAGE, STG = PA + 7 * RP / 4, NC = (PA + PW + NT - 1) / NT;
#else
    constexpr int NS = 2, STG = PA, NC = (PA + NT - 1) / NT;
#endif
    // stage s at wsm + s * STG: records [sub-block][token][2 pieces], [token pair] accumulator starts, scales, then (sm_80+) the raw weights
    // [7 words][RP]
    extern __shared__ __align__(16) uint4 wsm[];
    const int tid = threadIdx.x, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int row0 = glu ? blockIdx.x * (R / 2) : blockIdx.x * R, part = blockIdx.y;
    auto prow = [&](const int lr) -> int { return glu ? (lr < R / 2 ? row0 + lr : glu + row0 + lr - R / 2) : row0 + lr; };   // block row -> row
    const int gper = (G + parts - 1) / parts, g0 = part * gper, g1 = min(G, g0 + gper);
    const int tok0 = 0, rl = (tid >> 5) * RF * 16 + gid;         // the lane's rows: row0 + rl + 16 f + 8 u
    // word 0 of group 0 of a row (rows past yrows read row 0; their outputs are not stored)
    auto wrow = [&](const int r) -> const u32* { const int rr = r < yrows ? r : 0; return W + (size_t) (rr / CH) * G * 7 * CH + (rr % CH); };
    const bool up = (tig >> 1) != 0, odd = (tig & 1) != 0;
    const int w45 = 4 + (tig >> 1);                             // the word that holds bytes 16 + 2 tig, 17 + 2 tig
    // activation piece i (< PA) of a stage: offset in the group's block.  Tokens past K are staged too (whatever the buffer holds):
    // tokens are independent columns of the products, and their results are not stored
    auto aoff = [&](const int i) -> int { return i < ACT ? (i / (2 * TOK)) * 2 * KMAX + i % (2 * TOK) : (i < ACT + TOK / 2 ? 8 * KMAX + (i - ACT) : 8 * KMAX + KMAX / 2 + (i - ACT - TOK / 2)); };
    u32 rw[RF][2][3];
#if __CUDA_ARCH__ >= 800
#define WIDE_STAGE(g_, s_) { uint4* d_ = wsm + (s_) * STG; _Pragma("unroll") for (int c = 0; c < NC; ++c) { const int i = tid + c * NT; \
        if (i < PA) { if (!(WIDE_ABL & 16)) cp_async16(d_ + i, A + (size_t) (g_) * WIDE_GB + aoff(i)); } \
        else if (i < PA + PW) { const int q_ = (i - PA) / (R / 4), r_ = (i - PA) % (R / 4); \
            if (!(WIDE_ABL & 32)) cp_async16(d_ + PA + q_ * (RP / 4) + r_, wrow(prow(4 * r_)) + ((size_t) (g_) * 7 + q_) * CH); } } cp_async_commit(); }
#define WIDE_RAW(s_) { const u32* sw_ = (const u32*) (wsm + (s_) * STG + PA) + rl; _Pragma("unroll") for (int f = 0; f < RF; ++f) _Pragma("unroll") for (int u = 0; u < 2; ++u) { \
        rw[f][u][0] = sw_[tig * RP + 16 * f + 8 * u]; rw[f][u][1] = sw_[w45 * RP + 16 * f + 8 * u]; rw[f][u][2] = sw_[6 * RP + 16 * f + 8 * u]; } }
#else
    uint4 stg[NC];
    const u32* wr[RF][2];
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int u = 0; u < 2; ++u) wr[f][u] = wrow(prow(rl + 16 * f + 8 * u));
#define WIDE_LOADW(g_) { _Pragma("unroll") for (int f = 0; f < RF; ++f) _Pragma("unroll") for (int u = 0; u < 2; ++u) { const u32* b_ = wr[f][u] + (size_t) (g_) * 7 * CH; \
        rw[f][u][0] = b_[tig * CH]; rw[f][u][1] = b_[w45 * CH]; rw[f][u][2] = b_[6 * CH]; } }
#define WIDE_FETCH(g_) { _Pragma("unroll") for (int c = 0; c < NC; ++c) { const int i = tid + c * NT; if (i < PA) stg[c] = A[(size_t) (g_) * WIDE_GB + aoff(i)]; } }
#define WIDE_PUT(s_) { uint4* d_ = wsm + (s_) * STG; _Pragma("unroll") for (int c = 0; c < NC; ++c) { const int i = tid + c * NT; if (i < PA) d_[i] = stg[c]; } }
#endif
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) { if (g0 + s < g1) WIDE_STAGE(g0 + s, s) else cp_async_commit(); }
#else
    WIDE_LOADW(g0)
    WIDE_FETCH(g0) WIDE_PUT(0)
    if (g0 + 1 < g1) WIDE_FETCH(g0 + 1)
#endif
    float acc[RF][TF][4];
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int t = 0; t < TF; ++t) acc[f][t][0] = acc[f][t][1] = acc[f][t][2] = acc[f][t][3] = 0.0f;
    int s = 0;
    for (int g = g0; g < g1; ++g) {
#if __CUDA_ARCH__ >= 800
        cp_async_wait<NS - 2>();
        __syncthreads();
        {   // the stage of group g + NS - 1 was read in iteration g - 1, which every warp has finished
            const int sn = s + NS - 1 >= NS ? s - 1 : s + NS - 1;
            if (g + NS - 1 < g1) WIDE_STAGE(g + NS - 1, sn) else cp_async_commit();
        }
        WIDE_RAW(s)
#endif
        const uint2* sb = (const uint2*) (wsm + s * STG);
        const uint4* sc = wsm + s * STG + ACT;                     // accumulator starts by token pair
        const float2* sd = (const float2*) (wsm + s * STG + ACT + TOK / 2);   // scales by token pair
        // FP fragments at a time: decode them, then all their products (the next pass's decode overlaps this pass's mma)
#pragma unroll
        for (int f0 = 0; f0 < RF; f0 += FP) {
            u32 Af[FP][4][4]; float dA[FP][2], nA[FP][2];
#pragma unroll
            for (int f = 0; f < FP; ++f)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    u32 X[4], Yw[4]; float d;
#if WIDE_ABL & 1                                                // lab ablation: no trit decode
                    for (int j = 0; j < 4; ++j) { X[j] = rw[f0 + f][u][0] + j; Yw[j] = rw[f0 + f][u][1] ^ j; }
                    d = __int_as_float(rw[f0 + f][u][2] & 0x3FFFFFFF);
#else
                    wide_decode(rw[f0 + f][u][0], rw[f0 + f][u][1], rw[f0 + f][u][2], up, odd, X, Yw, d);
#endif
#pragma unroll
                    for (int j = 0; j < 4; ++j) { Af[f][j][u] = X[j]; Af[f][j][2 + u] = Yw[j]; }
                    dA[f][u] = d; nA[f][u] = -F_MAGIC_F * d;
                }
#if __CUDA_ARCH__ < 800
            if (g + 1 < g1) WIDE_LOADW(g + 1)
            __syncthreads();
            if (g + 1 < g1) {
                WIDE_PUT(s ^ 1)
                if (g + 2 < g1) WIDE_FETCH(g + 2)
            }
#endif
#pragma unroll
            for (int t0 = 0; t0 < TF; t0 += TP) {                 // TP token fragments at a time: TP x FP independent mma chains
                int D[TP][FP][4]; uint4 cs[TP];                     // accumulator starts of tokens tok0 + 8 t + 2 tig, + 1
#pragma unroll
                for (int tt = 0; tt < TP; ++tt) cs[tt] = sc[(tok0 >> 1) + (t0 + tt) * 4 + tig];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int tt = 0; tt < TP; ++tt) {
                        const uint2 b = sb[(j * TOK + tok0 + (t0 + tt) * 8 + gid) * 4 + tig];
#pragma unroll
                        for (int f = 0; f < FP; ++f) {
#if WIDE_ABL & 8                                                // lab ablation: no mma
                            if (j == 0) D[tt][f][0] = D[tt][f][1] = D[tt][f][2] = D[tt][f][3] = (int) cs[tt].z;
                            D[tt][f][0] ^= Af[f][j][0] ^ b.x; D[tt][f][1] ^= Af[f][j][1] ^ b.y; D[tt][f][2] ^= Af[f][j][2]; D[tt][f][3] ^= Af[f][j][3] ^ b.x;
#else
                            if (j == 0) mma_c(D[tt][f], Af[f][j], b.x, b.y, cs[tt]);
                        else mma_acc(D[tt][f], Af[f][j], b.x, b.y);
#endif
                        }
                    }
#pragma unroll
                for (int tt = 0; tt < TP; ++tt) {
                    const int t = t0 + tt;
                    const float2 dd = sd[(tok0 >> 1) + t * 4 + tig];
                    const float dx = dd.x, dy = dd.y;
#pragma unroll
                    for (int f = 0; f < FP; ++f) {
                        float* c = acc[f0 + f][t];
#if WIDE_ABL & 2                                                // lab ablation: one add instead of two FMAs
                        c[0] += __int_as_float(D[tt][f][0]); c[1] += __int_as_float(D[tt][f][1]); c[2] += __int_as_float(D[tt][f][2]); c[3] += __int_as_float(D[tt][f][3]);
                        (void) dx; (void) dy;
#else
                        c[0] = __fmaf_rn(__fmaf_rn(__int_as_float(D[tt][f][0]), dA[f][0], nA[f][0]), dx, c[0]);
                        c[1] = __fmaf_rn(__fmaf_rn(__int_as_float(D[tt][f][1]), dA[f][0], nA[f][0]), dy, c[1]);
                        c[2] = __fmaf_rn(__fmaf_rn(__int_as_float(D[tt][f][2]), dA[f][1], nA[f][1]), dx, c[2]);
                        c[3] = __fmaf_rn(__fmaf_rn(__int_as_float(D[tt][f][3]), dA[f][1], nA[f][1]), dy, c[3]);
#endif
                    }
                }
            }
        }
        s = s + 1 == NS ? 0 : s + 1;
    }
    if (glu) {                                                  // the up rows' sums go through shared memory to the gate rows' lanes
        float* xs = (float*) wsm;                                // [R / 2 rows][TOK] (the launch checks that it fits)
#if __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
#endif
        __syncthreads();
        if (rl >= R / 2) {
#pragma unroll
            for (int t = 0; t < TF; ++t)
#pragma unroll
                for (int f = 0; f < RF; ++f)
#pragma unroll
                    for (int e = 0; e < 4; ++e) xs[(rl - R / 2 + 16 * f + 8 * (e >> 1)) * TOK + t * 8 + 2 * tig + (e & 1)] = acc[f][t][e];
        }
        __syncthreads();
        if (rl < R / 2) {
#pragma unroll
            for (int t = 0; t < TF; ++t)
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    const int tok = tok0 + t * 8 + 2 * tig + v;
                    if (tok < K) {
                        const float ir = ss ? ssq_rms_inv(ss[tok], D_MODEL) : 1.0f;
#pragma unroll
                        for (int f = 0; f < RF; ++f)
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const int lr = rl + 16 * f + 8 * u;
                                Y[(size_t) tok * glu + row0 + lr] = silu_f(acc[f][t][u * 2 + v] * ir) * (xs[lr * TOK + t * 8 + 2 * tig + v] * ir);
                            }
                    }
                }
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < TF; ++t)
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int tok = tok0 + t * 8 + 2 * tig + v;
            if (tok < K) {
                const float ir = ss ? ssq_rms_inv(ss[tok], D_MODEL) : 1.0f;
#pragma unroll
                for (int f = 0; f < RF; ++f)
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int row = row0 + rl + 16 * f + 8 * u;
                        if (row < yrows) Y[((size_t) tok * parts + part) * yrows + row] = acc[f][t][u * 2 + v] * ir;
                    }
            }
        }
#undef WIDE_STAGE
#undef WIDE_RAW
#undef WIDE_LOADW
#undef WIDE_FETCH
#undef WIDE_PUT
}

// token embedding rows (PTQ1_0, Hadamard-latent): decode, Hadamard, signs.  rows: [k][1120 bytes]
__global__ void embed_kernel(const unsigned char* rows, const float* signs, float* dst) {
    __shared__ float s[1024];
    const int seg = blockIdx.x, k = blockIdx.y, tid = threadIdx.x;
    pdl_launch();
    pdl_wait();
    for (int e = tid; e < 1024; e += 256) {
        const int g = seg * 8 + (e >> 7), i = e & 127;
        const unsigned char* b = rows + (size_t) k * 1120 + g * 28;
        int by, n;
        if (i < 80) { by = i & 15; n = i >> 4; } else if (i < 120) { by = 16 + ((i - 80) & 7); n = (i - 80) >> 3; } else { by = 24 + ((i - 120) & 1); n = (i - 120) >> 1; }
        u32 q = b[by];
        for (int r = 0; r < n; ++r) q = (q * 3) & 0xFF;
        const float d = __half2float(__ushort_as_half((unsigned short) (b[26] | (b[27] << 8))));
        s[e] = (float) ((int) ((q * 3) >> 8) - 1) * d;
    }
    __syncthreads();
    for (int st = 0; st < 10; ++st) {
        const int h = 1 << st;
        for (int idx = tid; idx < 512; idx += 256) {
            const int j = ((idx >> st) << (st + 1)) | (idx & (h - 1));
            const float x = s[j], y = s[j + h];
            s[j] = x + y; s[j + h] = x - y;
        }
        __syncthreads();
    }
    for (int e = tid; e < 1024; e += 256) dst[(size_t) k * D_MODEL + seg * 1024 + e] = s[e] * 0.03125f * signs[seg * 1024 + e];
}

// ---------------------------------------------------------------------------------------------
// x[k][i] += sum over parts of y[k][part][off + i]
// ---------------------------------------------------------------------------------------------
template <int GRP>
__global__ void addres_kernel(float* x, const float* yp, int n, int parts, int yrows, int off, ssq_t* ssq) {
    const int k = blockIdx.y;
    float acc = 0;
    pdl_launch();
    pdl_wait();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float t = part_sum<GRP>(yp + (size_t) k * parts * yrows + off + i, parts, yrows);
        const float v = x[(size_t) k * n + i] + t;
        x[(size_t) k * n + i] = v;
        acc += v * v;
    }
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(ssq + k, (ssq_t) llrint((double) acc * 65536.0));
}

// x[k][i] += partial results of the previous matrix, summed in partition order (as part_sum_n): spread over many blocks, so that
// a prep that follows (with no partitions left to add) does not read many partitions from a few SMs
template <int GRP>
__global__ __launch_bounds__(256) void sumres_kernel(float* x, const float* yp, int n, int parts, int yrows) {
    const int k = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    pdl_launch();
    pdl_wait();
    if (i < n) x[(size_t) k * n + i] += part_sum<GRP>(yp + (size_t) k * parts * yrows + i, parts, yrows);
}

// F32 beta / alpha gate projections of the RMS-normalised activation
__global__ void gate_kernel(const float* x, const ssq_t* ssq, const float* nw, const half* wb, const half* wa, float* out, int K) {
    __shared__ float part[8][8];
    const int k0 = blockIdx.y * 8, row = blockIdx.x;
    const int nk = min(8, K - k0);
    const half* W = row < 48 ? wb + (size_t) row * D_MODEL : wa + (size_t) (row - 48) * D_MODEL;
    constexpr int NE = D_MODEL / 256;                           // elements tid + 256 j of a thread, added in order of j
    float acc[8], wv[NE], nv[NE];
#pragma unroll
    for (int j = 0; j < NE; ++j) { wv[j] = __half2float(W[threadIdx.x + 256 * j]); nv[j] = nw[threadIdx.x + 256 * j]; }   // constants
    pdl_launch();
    pdl_wait();
#pragma unroll
    for (int t0 = 0; t0 < 8; t0 += 2) {                         // the loads of two tokens in flight together
        float xs[2][NE], ir[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) if (t0 + t < nk) {
            ir[t] = ssq_rms_inv(ssq[k0 + t0 + t], D_MODEL);
#pragma unroll
            for (int j = 0; j < NE; ++j) xs[t][j] = x[(size_t) (k0 + t0 + t) * D_MODEL + threadIdx.x + 256 * j];
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            acc[t0 + t] = 0;
            if (t0 + t < nk) {
#pragma unroll
                for (int j = 0; j < NE; ++j) acc[t0 + t] += wv[j] * (xs[t][j] * ir[t] * nv[j]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) if (t < nk) {
        const float a = warp_sum(acc[t]);
        if ((threadIdx.x & 31) == 0) part[t][threadIdx.x >> 5] = a;
    }
    __syncthreads();
    if (threadIdx.x < nk) { float t = 0; for (int i = 0; i < 8; ++i) t += part[threadIdx.x][i]; out[(k0 + threadIdx.x) * GATE96 + row] = t; }
}

// depthwise conv (4 taps) + silu + l2 norm of q/k heads; 80 blocks of 128 channels
// raw_in (optional): recorded qkv channel inputs [k][10240] from a previous run (rollback replay); rec_out: record them
// KT >= K: the inputs of all tokens are loaded together (each summed in partition order, as part_sum)
// zs (optional): the first 48 blocks also sum the z-gate rows of the same matmul (zs[k][QKV + i], 6144 per token), so that the
// prep of the gated delta net's output reads one partition instead of many with its few blocks
// draft trees (TR): the step's last ns rows are leaves, the runner-up drafts of depths 1 .. ns (row K - ns + j is the sibling of chain row
// j + 1, so its parent is chain row j).  Rows are processed in the order chain 0, leaf 0, chain 1, leaf 1, ...; a leaf is evaluated from
// the state its chain sibling starts from, with the same arithmetic, and leaves the state as it was (so the state written is the chain's).
__device__ __forceinline__ int tree_row(int i, int K, int ns, bool& leaf) {
    leaf = false;
    if (ns <= 0 || i > 2 * ns) return i - (ns > 0 ? ns : 0);
    if (i & 1) { leaf = true; return K - ns + (i >> 1); }
    return i >> 1;
}
template <int KT, int GRP, bool TR, bool PDL>
__device__ __forceinline__ void convqk_step(const float* yA, int parts, int yrows, const float* ck, const float* st_in, float* st_out, float* qkv,
                              const float* raw_in, float* rec_out, int K, float* zs, int ns, bool fresh) {
    __shared__ float ps[4];
    const int b = blockIdx.x, tid = threadIdx.x, ch = b * 128 + tid;
    if constexpr (PDL) pdl_launch();
    float w0 = fresh ? 0.f : st_in[3 * ch], w1 = fresh ? 0.f : st_in[3 * ch + 1], w2 = fresh ? 0.f : st_in[3 * ch + 2];      // state of the previous step
    const float c0 = ck[4 * ch], c1 = ck[4 * ch + 1], c2 = ck[4 * ch + 2], c3 = ck[4 * ch + 3];
    if constexpr (PDL) pdl_wait();
    float vin[KT];
    if (raw_in) {
#pragma unroll
        for (int k = 0; k < KT; ++k) vin[k] = k < K ? raw_in[(size_t) k * QKV + ch] : 0.0f;
    } else {
        const float* ys[KT];
        int rw[KT];                                             // TR: row of the i-th token processed
#pragma unroll
        for (int k = 0; k < KT; ++k) { bool lf; rw[k] = TR ? tree_row(min(k, K - 1), K, ns, lf) : min(k, K - 1); ys[k] = yA + (size_t) rw[k] * parts * yrows + ch; }
        if (zs && b < D_INNER / 128) {                          // with the z rows' loads in flight together
            const float* ys2[2 * KT]; float t2[2 * KT];
#pragma unroll
            for (int k = 0; k < KT; ++k) { ys2[k] = ys[k]; ys2[KT + k] = ys[k] + QKV; }
            part_sum_n<2 * KT, GRP>(ys2, parts, yrows, t2);
#pragma unroll
            for (int k = 0; k < KT; ++k) { vin[k] = t2[k]; if (k < K) zs[(size_t) rw[k] * (QKV + D_INNER) + QKV + ch] = t2[KT + k]; }
        } else part_sum_n<KT, GRP>(ys, parts, yrows, vin);
    }
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        if (k >= K) break;
        bool leaf = false;
        const int row = TR ? tree_row(k, K, ns, leaf) : k;
        const float v = vin[k];
        if (rec_out) rec_out[(size_t) row * QKV + ch] = v;
        float o = silu_f(w0 * c0 + w1 * c1 + w2 * c2 + v * c3);
        if (!leaf) { w0 = w1; w1 = w2; w2 = v; }
        if (b < 32) {
            const float ss = warp_sum(o * o);
            if ((tid & 31) == 0) ps[tid >> 5] = ss;
            __syncthreads();
            o *= 1.0f / fmaxf(sqrtf(ps[0] + ps[1] + ps[2] + ps[3]), 1e-6f);
            __syncthreads();
        }
        qkv[(size_t) row * QKV + ch] = o;
    }
    st_out[3 * ch] = w0; st_out[3 * ch + 1] = w1; st_out[3 * ch + 2] = w2;
}
template <int KT, int GRP, bool TR = false>
__global__ void convqk_kernel(const float* yA, int parts, int yrows, const float* ck, const float* st_in, float* st_out, float* qkv,
                              const float* raw_in, float* rec_out, int K, float* zs, int ns) {
    convqk_step<KT, GRP, TR, true>(yA, parts, yrows, ck, st_in, st_out, qkv, raw_in, rec_out, K, zs, ns, false);
}

// gated delta net: 48 v-heads, 128x128 state per head (stored [head][col][row]); tokens are applied sequentially.
// KT >= K: the inputs of all tokens are loaded before the recurrence starts
template <int KT, bool TR, bool PDL>
__device__ __forceinline__ void gdn_step(const float* qkv, const float* g_raw, const float* dt_bias, const float* ssm_a,
                           const float* S_in, float* S_out, float* out, int K, int ns, bool fresh) {
    const int h = blockIdx.x, cgrp = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = cgrp * 8 + warp;
    const int nk = h % 16;
    const float* Sr = S_in + ((size_t) h * 128 + col) * 128;
    float* Sw = S_out + ((size_t) h * 128 + col) * 128;
    float s_[4];
    if constexpr (PDL) pdl_launch();
    for (int r = 0; r < 4; ++r) s_[r] = fresh ? 0.f : Sr[r * 32 + lane];         // state of the previous step: no kernel of this step writes it before
    const float sa_h = ssm_a[h], dtb = dt_bias[h];
    if constexpr (PDL) pdl_wait();
    float kr[KT][4], qr[KT][4], vv[KT], gb[KT], ga[KT];
#pragma unroll
    for (int k = 0; k < KT; ++k) if (k < K) {
        bool lf; const int row = TR ? tree_row(k, K, ns, lf) : k;
        const float* qk = qkv + (size_t) row * QKV;
#pragma unroll
        for (int r = 0; r < 4; ++r) { kr[k][r] = qk[2048 + nk * 128 + r * 32 + lane]; qr[k][r] = qk[nk * 128 + r * 32 + lane]; }
        vv[k] = qk[4096 + h * 128 + col]; gb[k] = g_raw[row * GATE96 + h]; ga[k] = g_raw[row * GATE96 + 48 + h];
    }
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        if (k >= K) break;
        bool leaf = false;
        const int row = TR ? tree_row(k, K, ns, leaf) : k;
        const float bet = 1.0f / (1.0f + expf(-gb[k]));
        const float gv = expf(sa_h * softplus_f(ga[k] + dtb));
        float kv = 0;
        for (int r = 0; r < 4; ++r) kv += s_[r] * kr[k][r];
        kv = warp_sum(kv);
        const float delta = (vv[k] - gv * kv) * bet;
        float acc = 0;
        if (TR) {
            for (int r = 0; r < 4; ++r) { const float t = gv * s_[r] + kr[k][r] * delta; if (!leaf) s_[r] = t; acc += t * qr[k][r]; }
        } else {
            for (int r = 0; r < 4; ++r) { s_[r] = gv * s_[r] + kr[k][r] * delta; acc += s_[r] * qr[k][r]; }
        }
        acc = warp_sum(acc) * 0.088388347648318447f;        // 1 / sqrt(128)
        if (lane == 0 && out) out[(size_t) row * D_INNER + h * 128 + col] = acc;
    }
    for (int r = 0; r < 4; ++r) Sw[r * 32 + lane] = s_[r];
}
template <int KT, bool TR = false>
__global__ void gdn_kernel(const float* qkv, const float* g_raw, const float* dt_bias, const float* ssm_a,
                           const float* S_in, float* S_out, float* out, int K, int ns) {
    gdn_step<KT, TR, true>(qkv, g_raw, dt_bias, ssm_a, S_in, S_out, out, K, ns, false);
}

// One contiguous run per slot, validated by the caller. Only its first block
// group runs. Each thread owns the same state elements throughout the run.
template<int GRP>
__global__ void batch_conv_kernel(const float* y, int parts, int rows, const float* ck,
                                  float* pool, float* qkv, float* zs, int K,
                                  const int* slots, const int* positions, float* prefix) {
    int i = blockIdx.y;
    const int slot = slots[i];
    if (i && slots[i-1] == slot) return;
    float* state = pool + (size_t)slot * 3 * QKV;
    for (; i < K && slots[i] == slot; ++i) {
        float* saved = prefix ? prefix + (i / 2) * 3 * QKV : state;
        convqk_step<1, GRP, false, false>(y + (size_t)i * parts * rows, parts, rows, ck,
            i & 1 ? saved : state, i & 1 ? state : saved, qkv + i * QKV, nullptr, nullptr, 1,
            zs ? zs + i * (QKV + D_INNER) : nullptr, 0, positions[i] == 0);
    }
}

__global__ void batch_gdn_kernel(const float* qkv, const float* gates, const float* dt,
                                 const float* a, float* pool, float* out, int K,
                                 const int* slots, const int* positions, float* prefix) {
    int i = blockIdx.z;
    const int slot = slots[i];
    if (i && slots[i-1] == slot) return;
    float* state = pool + (size_t)slot * 48 * 128 * 128;
    for (; i < K && slots[i] == slot; ++i) {
        float* saved = prefix ? prefix + (i / 2) * 48 * 128 * 128 : state;
        gdn_step<1, false, false>(qkv + i * QKV, gates + i * GATE96, dt, a,
            i & 1 ? saved : state, i & 1 ? state : saved, out + i * D_INNER, 1, 0, positions[i] == 0);
    }
}

// ---------------------------------------------------------------------------------------------
// wide steps (prefill) of the recurrent layers.  The 1..8-token kernels above are kept as they are, so narrow steps stay bit-identical.
// ---------------------------------------------------------------------------------------------
// beta / alpha projections: a block evaluates 8 rows for 8 tokens, so each activation it reads serves 8 rows
__global__ __launch_bounds__(256) void gate_wide_kernel(const float* x, const ssq_t* ssq, const float* nw, const half* wb, const half* wa, float* out, int K) {
    __shared__ float part[8][64];
    const int r0 = blockIdx.x * 8, k0 = blockIdx.y * 8, tid = threadIdx.x;
    const int nk = min(8, K - k0);
    float acc[8][8], ir[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) { ir[t] = t < nk ? ssq_rms_inv(ssq[k0 + t], D_MODEL) : 0.0f; for (int r = 0; r < 8; ++r) acc[r][t] = 0; }
    for (int e = tid; e < D_MODEL; e += 256) {
        float xn[8];
        const float nwe = nw[e];
#pragma unroll
        for (int t = 0; t < 8; ++t) xn[t] = t < nk ? x[(size_t) (k0 + t) * D_MODEL + e] * ir[t] * nwe : 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = r0 + r;
            const float w = __half2float(row < 48 ? wb[(size_t) row * D_MODEL + e] : wa[(size_t) (row - 48) * D_MODEL + e]);
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[r][t] += w * xn[t];
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) { const float v = warp_sum(acc[r][t]); if ((tid & 31) == 0) part[tid >> 5][r * 8 + t] = v; }
    __syncthreads();
    if (tid < 64 && (tid & 7) < nk) { float v = 0; for (int w = 0; w < 8; ++w) v += part[w][tid]; out[(k0 + (tid & 7)) * GATE96 + r0 + (tid >> 3)] = v; }
}

// wide steps: the beta / alpha gate projections on tensor cores.  The weights are fp16 (exact as mma operands); the normalised input
// (x / rms * w, rounded as gate_kernel rounds it) is split into two fp16 parts hi + lo (about 22 significant bits), so the two mma
// products accumulate in fp32 what the fp32 kernel computes, to fp32 rounding.  A block takes 8 tokens and all 96 rows; its NWG warps
// split the 5120 columns and their partial sums are added in a fixed order.
__device__ __forceinline__ void hmma16816(float (&d)[4], const u32 a0, const u32 a1, const u32 a2, const u32 a3, const u32 b0, const u32 b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1));
#endif
}
__device__ __forceinline__ void split_h2(const float v0, const float v1, u32& hi, u32& lo) {
    const half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
    const half l0 = __float2half_rn(v0 - __half2float(h0)), l1 = __float2half_rn(v1 - __half2float(h1));
    hi = (u32) __half_as_ushort(h0) | ((u32) __half_as_ushort(h1) << 16); lo = (u32) __half_as_ushort(l0) | ((u32) __half_as_ushort(l1) << 16);
}
#ifndef GATE_NWG
#define GATE_NWG 16                                             // warps per block
#endif
#ifndef GATE_MT
#define GATE_MT 1                                               // 16-row tiles per block (of 6)
#endif
template <int NWG, int MT>
__global__ __launch_bounds__(NWG * 32) void gate_mma_kernel(const float* x, const ssq_t* ssq, const float* nw, const half* wb, const half* wa, float* out, int K) {
    __shared__ float part[NWG][8][16 * MT];
    const int k0 = blockIdx.x * 8, m0 = blockIdx.y * MT, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tok = min(k0 + gid, K - 1);                       // the B fragment's column (token) of this lane
    const float ir = ssq_rms_inv(ssq[tok], D_MODEL);
    const float* xr = x + (size_t) tok * D_MODEL + 2 * tig;
    const float* nr = nw + 2 * tig;
    const u32* wr[MT][2];                                       // rows 16 (m0 + m) + gid (+ 8) of the block's row tiles, column 2 tig
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int u = 0; u < 2; ++u) { const int r = 16 * (m0 + m) + gid + 8 * u; wr[m][u] = (const u32*) ((r < 48 ? wb + (size_t) r * D_MODEL : wa + (size_t) (r - 48) * D_MODEL) + 2 * tig); }
    float acc[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    constexpr int EW = D_MODEL / NWG;
    const int e0 = warp * EW;
#pragma unroll 4
    for (int e = e0; e < e0 + EW; e += 16) {
        const float2 xa = *(const float2*) (xr + e), xb = *(const float2*) (xr + e + 8);
        const float2 na = *(const float2*) (nr + e), nb = *(const float2*) (nr + e + 8);
        u32 bh0, bl0, bh1, bl1;
        split_h2(xa.x * ir * na.x, xa.y * ir * na.y, bh0, bl0);
        split_h2(xb.x * ir * nb.x, xb.y * ir * nb.y, bh1, bl1);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const u32 a0 = wr[m][0][e >> 1], a1 = wr[m][1][e >> 1], a2 = wr[m][0][(e >> 1) + 4], a3 = wr[m][1][(e >> 1) + 4];
            hmma16816(acc[m], a0, a1, a2, a3, bh0, bh1);
            hmma16816(acc[m], a0, a1, a2, a3, bl0, bl1);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {                              // c0: (row gid, token 2 tig), c1: (gid, 2 tig + 1), c2, c3: row gid + 8
        part[warp][2 * tig][16 * m + gid] = acc[m][0]; part[warp][2 * tig + 1][16 * m + gid] = acc[m][1];
        part[warp][2 * tig][16 * m + gid + 8] = acc[m][2]; part[warp][2 * tig + 1][16 * m + gid + 8] = acc[m][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 8 * 16 * MT; i += NWG * 32) {
        const int t = i / (16 * MT), r = i % (16 * MT);
        if (k0 + t < K) { float v = 0; for (int w = 0; w < NWG; ++w) v += part[w][t][r]; out[(k0 + t) * GATE96 + 16 * m0 + r] = v; }
    }
}

// depthwise conv: no recurrence, so every (channel, token) is independent; the inputs before the step come from the state.  A block
// takes 128 channels and TT tokens, so each token's inputs (column partials) are read once instead of once per tap
template <int TT>
__global__ __launch_bounds__(128) void convqk_wide_kernel(const float* yA, int parts, int yrows, const float* ck, const float* st_in, float* st_out, float* qkv, int K) {
    __shared__ float ps[TT][4];
    const int b = blockIdx.x, k0 = blockIdx.y * TT, tid = threadIdx.x, ch = b * 128 + tid;
    float x[TT + 3];                                            // inputs of tokens k0 - 3 .. k0 + TT - 1
#pragma unroll
    for (int j = 0; j < TT + 3; ++j) {
        const int kk = k0 - 3 + j;
        x[j] = kk < 0 ? st_in[3 * ch + 3 + kk] : (kk < K ? part_sum(yA + (size_t) kk * parts * yrows + ch, parts, yrows) : 0.0f);
    }
    const float c0 = ck[4 * ch], c1 = ck[4 * ch + 1], c2 = ck[4 * ch + 2], c3 = ck[4 * ch + 3];
    float o[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) o[t] = silu_f(x[t] * c0 + x[t + 1] * c1 + x[t + 2] * c2 + x[t + 3] * c3);
    if (b < 32) {
#pragma unroll
        for (int t = 0; t < TT; ++t) { const float ss = warp_sum(o[t] * o[t]); if ((tid & 31) == 0) ps[t][tid >> 5] = ss; }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < TT; ++t) o[t] *= 1.0f / fmaxf(sqrtf(ps[t][0] + ps[t][1] + ps[t][2] + ps[t][3]), 1e-6f);
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int k = k0 + t;
        if (k < K) qkv[(size_t) k * QKV + ch] = o[t];
    }
    // Only tile zero reads history. Give it all three writes as well so
    // in-place state is safe even if the last tile runs first (K >= 9).
    if (k0 == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int k = K - 3 + j;
            st_out[3 * ch + j] = k < TT ? x[k + 3] :
                part_sum(yA + (size_t) k * parts * yrows + ch, parts, yrows);
        }
    }
}

// gated delta net over many tokens: the keys, queries, values and gates of TT tokens are staged in shared memory once per block
// (they are the same for all 128 columns of a head), and the two reductions of a token are done together:
// with S the state before the token, out = g (S q) + delta (k q), delta = (v - g (S k)) beta
#ifndef GDN_TT
#define GDN_TT 32                                               // tokens staged at a time
#endif
#ifndef GDN_NTH
#define GDN_NTH 128                                             // threads per block (GDN_L per column group)
#endif
#ifndef GDN_L
#define GDN_L 8                                                 // lanes per column (each holds 128 / GDN_L state rows)
#endif
#ifndef GDN_CPT
#define GDN_CPT 4                                               // columns per thread (sharing its keys and queries)
#endif
template <int TT, int NTH>
__global__ __launch_bounds__(NTH) void gdn_wide_kernel(const float* qkv, const float* g_raw, const float* dt_bias, const float* ssm_a,
                                                       const float* S_in, float* S_out, float* out, int K) {
    // block: NC columns of one head.  L lanes per column group; lane j holds rows 4 j + 4 L i + (0..3), i < NR / 4, of CPT columns
    // (cl + NTH / L * cc), which share the lane's keys and queries (loaded from shared memory once for all of them)
    constexpr int L = GDN_L, CPT = GDN_CPT, NR = 128 / L, NG = NTH / L, NC = NG * CPT;
    __shared__ __align__(16) float sk[TT][128];
    __shared__ __align__(16) float sq[TT][128];
    __shared__ float sv[TT][NC], sg[TT], sbt[TT], skq[TT];
    const int h = blockIdx.x, cgrp = blockIdx.y, tid = threadIdx.x, sub = tid % L, cl = tid / L;
    const int nk = h % 16;
    float s_[CPT][NR];
#pragma unroll
    for (int cc = 0; cc < CPT; ++cc) {
        const float* Sr = S_in + ((size_t) h * 128 + cgrp * NC + cc * NG + cl) * 128;
#pragma unroll
        for (int i = 0; i < NR / 4; ++i) { const float4 v = *(const float4*) (Sr + 4 * L * i + 4 * sub); s_[cc][4 * i] = v.x; s_[cc][4 * i + 1] = v.y; s_[cc][4 * i + 2] = v.z; s_[cc][4 * i + 3] = v.w; }
    }
    // the next chunk's keys, queries, values and gate inputs are loaded into registers while the current chunk is processed
    constexpr int NK4 = TT * 32 / NTH, NV = TT * NC / NTH;      // float4 of keys (and of queries), values per thread
    static_assert(TT * 32 % NTH == 0 && TT * NC % NTH == 0 && TT <= NTH, "gdn staging");
    float4 pk[NK4], pq[NK4]; float pv[NV], pb = 0.0f, pa = 0.0f;
    auto fetch = [&](const int k0) {
#pragma unroll
        for (int c = 0; c < NK4; ++c) {
            const int i = tid + c * NTH, t = i >> 5, e = (i & 31) * 4;
            if (k0 + t < K) { const float* qk = qkv + (size_t) (k0 + t) * QKV; pk[c] = *(const float4*) (qk + 2048 + nk * 128 + e); pq[c] = *(const float4*) (qk + nk * 128 + e); }
        }
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            const int i = tid + c * NTH, t = i / NC;
            if (k0 + t < K) pv[c] = qkv[(size_t) (k0 + t) * QKV + 4096 + h * 128 + cgrp * NC + i % NC];
        }
        if (tid < TT && k0 + tid < K) { pb = g_raw[(k0 + tid) * GATE96 + h]; pa = g_raw[(k0 + tid) * GATE96 + 48 + h]; }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += TT) {
        const int nt = min(TT, K - k0);
#pragma unroll
        for (int c = 0; c < NK4; ++c) {
            const int i = tid + c * NTH, t = i >> 5, e = (i & 31) * 4;
            if (t < nt) { *(float4*) &sk[t][e] = pk[c]; *(float4*) &sq[t][e] = pq[c]; }
        }
#pragma unroll
        for (int c = 0; c < NV; ++c) { const int i = tid + c * NTH; if (i / NC < nt) sv[i / NC][i % NC] = pv[c]; }
        if (tid < nt) {
            sbt[tid] = 1.0f / (1.0f + expf(-pb));
            sg[tid] = expf(ssm_a[h] * softplus_f(pa + dt_bias[h]));
        }
        if (k0 + TT < K) fetch(k0 + TT);
        __syncthreads();
        for (int t = tid >> 5; t < nt; t += NTH / 32) {
            float p = 0;
#pragma unroll
            for (int r = 0; r < 4; ++r) p += sk[t][r * 32 + (tid & 31)] * sq[t][r * 32 + (tid & 31)];
            p = warp_sum(p);
            if ((tid & 31) == 0) skq[t] = p;
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            float kr[NR], qr[NR], a[CPT], c[CPT];
#pragma unroll
            for (int i = 0; i < NR / 4; ++i) {
                const float4 kv = *(const float4*) &sk[t][4 * L * i + 4 * sub], qv = *(const float4*) &sq[t][4 * L * i + 4 * sub];
                kr[4 * i] = kv.x; kr[4 * i + 1] = kv.y; kr[4 * i + 2] = kv.z; kr[4 * i + 3] = kv.w;
                qr[4 * i] = qv.x; qr[4 * i + 1] = qv.y; qr[4 * i + 2] = qv.z; qr[4 * i + 3] = qv.w;
            }
#pragma unroll
            for (int cc = 0; cc < CPT; ++cc) {
                a[cc] = 0; c[cc] = 0;
#pragma unroll
                for (int i = 0; i < NR / 4; ++i) {
                    const float* sr = &s_[cc][4 * i];
                    a[cc] += sr[0] * kr[4 * i] + sr[1] * kr[4 * i + 1] + sr[2] * kr[4 * i + 2] + sr[3] * kr[4 * i + 3];
                    c[cc] += sr[0] * qr[4 * i] + sr[1] * qr[4 * i + 1] + sr[2] * qr[4 * i + 2] + sr[3] * qr[4 * i + 3];
                }
            }
#pragma unroll
            for (int o = L / 2; o > 0; o >>= 1)
#pragma unroll
                for (int cc = 0; cc < CPT; ++cc) { a[cc] += __shfl_xor_sync(0xFFFFFFFFu, a[cc], o); c[cc] += __shfl_xor_sync(0xFFFFFFFFu, c[cc], o); }
            const float gv = sg[t], bt = sbt[t], kq = skq[t];
#pragma unroll
            for (int cc = 0; cc < CPT; ++cc) {
                const float delta = (sv[t][cc * NG + cl] - gv * a[cc]) * bt;
#pragma unroll
                for (int r = 0; r < NR; ++r) s_[cc][r] = gv * s_[cc][r] + kr[r] * delta;
                if (sub == 0 && out) out[(size_t) (k0 + t) * D_INNER + h * 128 + cgrp * NC + cc * NG + cl] = (gv * c[cc] + delta * kq) * 0.088388347648318447f;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int cc = 0; cc < CPT; ++cc) {
        float* Sw = S_out + ((size_t) h * 128 + cgrp * NC + cc * NG + cl) * 128;
#pragma unroll
        for (int i = 0; i < NR / 4; ++i) *(float4*) (Sw + 4 * L * i + 4 * sub) = make_float4(s_[cc][4 * i], s_[cc][4 * i + 1], s_[cc][4 * i + 2], s_[cc][4 * i + 3]);
    }
}

// ---------------------------------------------------------------------------------------------
// full attention: prep (norms + rope, KV store) and the per-head softmax
// yA rows: q 12288 (24 heads x [256 q | 256 gate]) | k 1024 | v 1024
// KV layout per layer: [kvhead 4][ctx][256] fp16; with TR_KV8=1 (kv8): int8 [kvhead 4][ctx][256], then fp16 scales [4][ctx][8], one per
// 32 dimensions (q8_0 style: d = max|x| / 127, q = round(x / d), x ~ q d).  Same base pointers (kc / vc), reinterpreted.
// ---------------------------------------------------------------------------------------------
// A slot holds all four heads, including the trailing scale plane for Q8.
struct AttentionRows {
    const int *slots, *positions;
    __device__ size_t offset(int row, int ctx, bool q8) const {
        return (size_t) slots[row] * 4 * ctx * (q8 ? 136 : 256); // half elements
    }
};
template<bool Batch>
using AttentionPos = std::conditional_t<Batch, AttentionRows, const int*>;

template <int GRP = 1, bool Batch = false>
__global__ void attn_prep_kernel(const float* yA, int parts, int yrows, const float* qn, const float* kn,
                                 float* Q, float* gate, half* kc, half* vc, int ctx, int pos, float theta_base, int hb0, AttentionPos<Batch> posd = {}, int nc = 1 << 30,
                                 int kv8 = 0) {
    pdl_launch();
    pdl_wait();
    if constexpr (Batch) {
        const int row = blockIdx.y;
        const size_t off = posd.offset(row, ctx, kv8);
        kc += off;
        vc += off;
        pos = posd.positions[row] - row; // the address and RoPE below add row
    } else if (posd) pos = *posd;                                   // graph replay: the position lives in device memory
    __shared__ float sh[256];
    __shared__ float ps[8];
    const int hb = blockIdx.x + hb0, k = blockIdx.y, tid = threadIdx.x;   // 256 threads = 256 dims; hb0 = 24 skips the query heads
    const int src = hb < 24 ? hb * 512 + tid : (hb < 28 ? 12288 + (hb - 24) * 256 + tid : 13312 + (hb - 28) * 256 + tid);
    float v = part_sum<GRP>(yA + (size_t) k * parts * yrows + src, parts, yrows);
    const bool has_kv = hb >= 24;
    if (hb < 24) {
        const float gt = part_sum<GRP>(yA + (size_t) k * parts * yrows + hb * 512 + 256 + tid, parts, yrows);
        gate[(size_t) k * D_INNER + hb * 256 + tid] = 1.0f / (1.0f + expf(-gt));
    }
    if (hb < 28) {
        const float ss = warp_sum(v * v);
        if ((tid & 31) == 0) ps[tid >> 5] = ss;
        __syncthreads();
        float t = 0; for (int i = 0; i < 8; ++i) t += ps[i];
        v *= 1.0f / sqrtf(t / 256.0f + 1e-6f);
        v *= (hb < 24 ? qn[tid] : kn[tid]);
        sh[tid] = v;
        __syncthreads();
        if (tid < 64) {                         // rope on the first 64 dims: pairs (i, i + 32)
            const int i = tid & 31;
            const float th = (float) (pos + (k < nc ? k : k - nc + 1)) * powf(theta_base, -2.0f * i / 64.0f);   // tree leaves: their depth
            const float c = cosf(th), s = sinf(th);
            const float x0 = sh[i], x1 = sh[i + 32];
            v = tid < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
    }
    if (hb < 24) Q[((size_t) k * 24 + hb) * 256 + tid] = v;
    else if (kv8) {                                          // 8-bit cache: one warp = one group of 32 dimensions
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        const float d = am / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        signed char* base = (signed char*) (hb < 28 ? kc : vc);
        const size_t row = (size_t) ((hb - 24) & 3) * ctx + (pos + k);
        base[row * 256 + tid] = (signed char) __float2int_rn(v * id);
        if ((tid & 31) == 0) ((half*) (base + (size_t) 4 * ctx * 256))[row * 8 + (tid >> 5)] = __float2half(d);
    }
    else if (hb < 28) kc[((size_t) (hb - 24) * ctx + (pos + k)) * 256 + tid] = __float2half(v);
    else vc[((size_t) (hb - 28) * ctx + (pos + k)) * 256 + tid] = __float2half(v);
    (void) has_kv;
}

// block (head, group of T tokens).  The KV entries are read once for all T tokens; softmax is evaluated online over chunks of 512
// positions (running maximum, rescaled accumulators), so no per-position storage of the whole context is needed.  The reduction
// order does not depend on T, so T = 1 / 4 / 8 give bit-identical results.
static const int ACH = 512;
template <int T>
__global__ __launch_bounds__(256, 1) void attn_kernel(const float* Q, const float* gate, const half* kc, const half* vc, int ctx, int pos, float* out, int K, int pstart,
                                                     const int* posd = nullptr) {
    pdl_launch();
    pdl_wait();
    if (posd) pos = *posd;
    __shared__ float sc[T][ACH];
    __shared__ float red[T][32];
    __shared__ float mxn[T], scl[T], sumt[T], mxo[T];
    const int h = blockIdx.x, k0 = blockIdx.y * T, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nt = min(T, K - k0), kvh = h / 6;
    const int L = pos + k0 + nt;                       // positions pstart..L-1 can be visible to some token of the group
    const half* Kp = kc + (size_t) kvh * ctx * 256;
    const half* Vp = vc + (size_t) kvh * ctx * 256;
    float qr[T][8];                                    // [token][dim slot]
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) qr[t][m] = t < nt ? Q[((size_t) (k0 + t) * 24 + h) * 256 + m * 32 + lane] : 0.0f;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    if (tid < T) { mxo[tid] = -1e30f; sumt[tid] = 0.0f; }
    __syncthreads();

    const int rt = tid & (T - 1), rp = tid / T;        // reduction role: token, partial
    for (int c0 = pstart; c0 < L; c0 += ACH) {
        const int n = min(ACH, L - c0);
        // scores: one warp per position
        for (int i = warp; i < n; i += 8) {
            const half* kr = Kp + (size_t) (c0 + i) * 256 + lane;
            float s[T];
            {
                float kv = __half2float(kr[0]);
#pragma unroll
                for (int t = 0; t < T; ++t) s[t] = qr[t][0] * kv;
#pragma unroll
                for (int m = 1; m < 8; ++m) {
                    kv = __half2float(kr[m * 32]);
#pragma unroll
                    for (int t = 0; t < T; ++t) s[t] += qr[t][m] * kv;
                }
            }
            // reduce T values over 32 lanes: recursive halving while more than one value is left, then plain xor rounds
            int o = 16, left = T, t = 0;
#pragma unroll
            for (int r = 0; r < 3; ++r) if (left > 1) {
                left >>= 1;
                const bool up = (lane & o) != 0;
#pragma unroll
                for (int x = 0; x < T / 2; ++x) if (x < left) {
                    const float snd = up ? s[x] : s[x + left];
                    s[x] = (up ? s[x + left] : s[x]) + __shfl_xor_sync(0xFFFFFFFFu, snd, o);
                }
                t = t * 2 + (up ? 1 : 0);
                o >>= 1;
            }
            float v = s[0];
            const int rest = o;
#pragma unroll
            for (int r = 0; r < 5; ++r) { if (o > 0) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); o >>= 1; } }
            if ((lane & (2 * rest - 1)) == 0) sc[t][i] = (t < nt && c0 + i <= pos + k0 + t) ? v * 0.0625f : -1e30f;
        }
        __syncthreads();
        // chunk maximum per token: 32 partial maxima, then T threads combine
        if (rp < 32) {
            float m = -1e30f;
            for (int i = rp; i < n; i += 32) m = fmaxf(m, sc[rt][i]);
            red[rt][rp] = m;
        }
        __syncthreads();
        if (tid < T) {
            float m = -1e30f;
            for (int p = 0; p < 32; ++p) m = fmaxf(m, red[tid][p]);
            const float nm = fmaxf(mxo[tid], m);
            mxn[tid] = nm; scl[tid] = expf(mxo[tid] - nm);
        }
        __syncthreads();
        if (rp < 32) {
            float su = 0;
            for (int i = rp; i < n; i += 32) { const float e = expf(sc[rt][i] - mxn[rt]); sc[rt][i] = e; su += e; }
            red[rt][rp] = su;
        }
        __syncthreads();
        if (tid < T) {
            float su = 0; for (int p = 0; p < 32; ++p) su += red[tid][p];
            sumt[tid] = sumt[tid] * scl[tid] + su; mxo[tid] = mxn[tid];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] *= scl[t];
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            const float v = __half2float(Vp[(size_t) (c0 + i) * 256 + tid]);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += sc[t][i] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < T; ++t) if (t < nt) {
        const int k = k0 + t;
        out[(size_t) k * D_INNER + h * 256 + tid] = acc[t] / sumt[t] * gate[(size_t) k * D_INNER + h * 256 + tid];
    }
}

// narrow steps (K <= 8): attention split over the KV range (flash decoding).  Block (kv head, split of SP positions) scores its
// positions against the 6 query heads of the kv head and the step's tokens, in chunks of AS_CP positions staged in shared memory
// (NB = 2: the next chunk loads while this one is used), with the softmax kept online across chunks; it leaves per (token, head,
// split) the maximum, the sum of exponentials and the unnormalised output, and prep mode 4 combines the splits in order and
// applies the gate.  A (token, head) pair is evaluated the same way whatever the other tokens of the step are (masked positions
// add exact zeros, chunks past a token's position leave its state unchanged), so narrow steps stay bit-identical.  The grid
// covers the whole context; splits past the step return at once.
// The 6 query heads of a kv head are split over 6 / HB blocks (HB = 3 up to 8K of context: twice the blocks at short positions;
// both read the same keys and values, mostly from L2).  Roles: pair q (= token * HB + head of the block) is scored by warp q % 8,
// whose lanes hold 4 positions x a quarter of the dimensions; the warp keeps the pair's running maximum and sum.  Values: thread
// owns 2 dimensions for one half of each chunk's positions.
static const int AS_NT = 256, AS_TT = 4, AS_CP = 32, AS_KS = 264;  // threads; tokens per pass; positions per chunk; padded key row (halves)
#define AS_SMEM(NB, HB) ((AS_TT * (HB) * 256 + AS_TT * (HB) * AS_CP + AS_TT * (HB)) * 4 + (NB) * AS_CP * (AS_KS + 256) * 2)
__device__ __forceinline__ void as_copy16(void* s, const void* g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32) __cvta_generic_to_shared(s)), "l"(g) : "memory");
#else
    *(uint4*) s = *(const uint4*) g;
#endif
}
__device__ __forceinline__ void as_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void as_wait() {        // all but the N most recent groups complete
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void h8_to_f(const uint4 w, float (&f)[8]) {
    float2 t = __half22float2(*(const __half2*) &w.x); f[0] = t.x; f[1] = t.y;
    t = __half22float2(*(const __half2*) &w.y); f[2] = t.x; f[3] = t.y;
    t = __half22float2(*(const __half2*) &w.z); f[4] = t.x; f[5] = t.y;
    t = __half22float2(*(const __half2*) &w.w); f[6] = t.x; f[7] = t.y;
}

// ---- 8-bit KV cache (TR_KV8=1; layout at attn_prep_kernel).  The attention kernels dequantise a chunk of positions into the same FP16
// shared-memory rows as the FP16 cache (q * d rounded to FP16 once), so their arithmetic after the load is unchanged.  From sm_80 the
// raw chunk (int8 rows + scales, KV8_ROW bytes per position) is staged with cp.async (double buffered) and converted shared -> shared
// once it has arrived; before sm_80 each thread loads its pieces into registers, then dequantises and stores them.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TR_CPASYNC 1
#else
#define TR_CPASYNC 0
#endif
static const int KV8_ROW = 544;                                 // staged bytes per position: K 256 | V 256 int8, then K 16 | V 16 scale bytes
struct KV8p { const signed char* q; const half* s; };
__device__ __forceinline__ KV8p kv8_at(const half* base, int g, int ctx) {
    const signed char* b = (const signed char*) base;
    return { b + (size_t) g * ctx * 256, (const half*) (b + (size_t) 4 * ctx * 256) + (size_t) g * ctx * 8 };
}
// 16 int8 (a 16-byte piece) times an FP16 scale into 16 FP16 (two 16-byte pieces): exact int8 -> FP16 by the 1024 + x exponent trick,
// then one rounding in the product
__device__ __forceinline__ void kv8_deq16(const uint4 w, const half d, uint4& o0, uint4& o1) {
    const __half2 off = __float2half2_rn(1152.0f), d2 = __half2half2(d);
    const u32 in[4] = { w.x ^ 0x80808080u, w.y ^ 0x80808080u, w.z ^ 0x80808080u, w.w ^ 0x80808080u };
    u32 r[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 x0 = __byte_perm(in[i], 0x64646464u, 0x4140), x1 = __byte_perm(in[i], 0x64646464u, 0x4342);
        const __half2 t0 = __hmul2(__hsub2(*(const __half2*) &x0, off), d2), t1 = __hmul2(__hsub2(*(const __half2*) &x1, off), d2);
        r[2 * i] = *(const u32*) &t0; r[2 * i + 1] = *(const u32*) &t1;
    }
    o0 = make_uint4(r[0], r[1], r[2], r[3]); o1 = make_uint4(r[4], r[5], r[6], r[7]);
}
// raw bytes of positions pc .. pc + CP - 1 (lo <= p < hi, p < pend) into stg: [CP][K 256 | V 256], then [CP][K 8 | V 8 scales]
// TREE: position rp is read from slot rs (draft-tree leaves, as ad_load)
template <int NT, int CP, bool TREE = false>
__device__ __forceinline__ void kv8_stage(char* stg, const KV8p k, const KV8p v, int pc, int pend, int lo, int hi, int tid, int rp = -1, int rs = 0) {
    constexpr int U = (CP * 32 + NT - 1) / NT;
    const int lo_ = max(lo, pc), hi_ = min(min(hi, pend), pc + CP);         // rows lo_ - pc <= r < hi_ - pc
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = i & 31, p = pc + r, ps = TREE && p == rp ? rs : p;
        if ((CP * 32 % NT == 0 || i < CP * 32) && p >= lo_ && p < hi_) as_copy16(stg + i * 16, (q < 16 ? k.q : v.q) + (size_t) ps * 256 + (q & 15) * 16);
    }
    if (tid < 2 * CP) { const int r = tid >> 1, p = pc + r, ps = TREE && p == rp ? rs : p; if (p >= lo_ && p < hi_) as_copy16(stg + CP * 512 + tid * 16, ((tid & 1) ? v.s : k.s) + (size_t) ps * 8); }
}
// row offset (halves) of 8-dimension piece q of row r: swizzled rows of 256 (attn_dec_kernel) or padded rows of AW_S (attn_wide2_kernel)
template <bool SWZ> __device__ __forceinline__ int kv8_off(int r, int q) { return SWZ ? r * 256 + ((q ^ (r & 7)) << 3) : r * (256 + 8) + q * 8; }
// a staged chunk into FP16 rows (zero from pend): 16-byte piece i = (row, K/V, 16 dims) -> two 16-byte FP16 pieces
template <int NT, int CP, bool SWZ>
__device__ __forceinline__ void kv8_convert(const char* stg, half* sK, half* sV, int pc, int pend, int tid) {
    constexpr int U = (CP * 32 + NT - 1) / NT;
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = i & 31, dq = q & 15;
        if (CP * 32 % NT != 0 && i >= CP * 32) break;
        uint4 o0 = make_uint4(0, 0, 0, 0), o1 = o0;
        if (pc + r < pend) kv8_deq16(*(const uint4*) (stg + i * 16), *(const half*) (stg + CP * 512 + r * 32 + (q >> 4) * 16 + (dq >> 1) * 2), o0, o1);
        half* d = q < 16 ? sK : sV;
        *(uint4*) (d + kv8_off<SWZ>(r, 2 * dq)) = o0; *(uint4*) (d + kv8_off<SWZ>(r, 2 * dq + 1)) = o1;
    }
}
// before sm_80: positions lo <= p < hi of the chunk straight into FP16 rows (all loads first, then dequantise and store; zero from pend)
template <int NT, int CP, bool SWZ, bool TREE = false>
__device__ __forceinline__ void kv8_load_direct(half* sK, half* sV, const KV8p k, const KV8p v, int pc, int pend, int lo, int hi, int tid, int rp = -1, int rs = 0) {
    constexpr int U = (CP * 32 + NT - 1) / NT;
    const int lo_ = max(lo, pc), hi_ = min(hi, pc + CP);
    uint4 w[U]; unsigned short d[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = i & 31, p = pc + r, ps = TREE && p == rp ? rs : p;
        w[u] = make_uint4(0, 0, 0, 0); d[u] = 0;
        if ((CP * 32 % NT == 0 || i < CP * 32) && p >= lo_ && p < hi_ && p < pend) {
            w[u] = __ldg((const uint4*) ((q < 16 ? k.q : v.q) + (size_t) ps * 256 + (q & 15) * 16));
            d[u] = __ldg((const unsigned short*) ((q < 16 ? k.s : v.s) + (size_t) ps * 8 + ((q & 15) >> 1)));
        }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = i & 31, dq = q & 15, p = pc + r;
        if ((CP * 32 % NT == 0 || i < CP * 32) && p >= lo_ && p < hi_) {
            uint4 o0, o1; kv8_deq16(w[u], __ushort_as_half(d[u]), o0, o1);
            half* dd = q < 16 ? sK : sV;
            *(uint4*) (dd + kv8_off<SWZ>(r, 2 * dq)) = o0; *(uint4*) (dd + kv8_off<SWZ>(r, 2 * dq + 1)) = o1;
        }
    }
}
template <int NB, int AS_HB, bool Batch = false>
__global__ __launch_bounds__(AS_NT) void attn_split_kernel(const float* Q, const half* kc, const half* vc, int ctx, int K, int SP, int smax,
                                                           float* part, float2* ml, AttentionPos<Batch> posd, int pos) {
    constexpr int NU = (AS_TT * AS_HB + 7) / 8;                 // pairs per warp
    extern __shared__ __align__(16) float as_smem[];
    float* sQ = as_smem;                                        // [pair][256]: queries, pair = token * 6 + head of this kv head
    float* sS = sQ + AS_TT * AS_HB * 256;                       // [pair][AS_CP]: exponentials of the chunk
    float* sC = sS + AS_TT * AS_HB * AS_CP;                     // [pair]: rescale of the running output for this chunk
    half* sK0 = (half*) (sC + AS_TT * AS_HB);                   // NB x [AS_CP][AS_KS] keys, then NB x [AS_CP][256] values
    half* sV0 = sK0 + NB * AS_CP * AS_KS;
    pdl_launch();
    if constexpr (Batch) {
        const int row = blockIdx.z;
        const size_t off = posd.offset(row, ctx, false);
        kc += off;
        vc += off;
        Q += (size_t) row * D_INNER;
        part += (size_t) row * D_INNER * smax;
        ml += (size_t) row * 24 * smax;
        pos = posd.positions[row];
        K = 1;
    } else if (posd) pos = *posd;                                      // uploaded before the step: no kernel of the step writes it
    constexpr int AS_NH = 6 / AS_HB;
    const int g = blockIdx.x / AS_NH, hb = g * 6 + (blockIdx.x % AS_NH) * AS_HB, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int Lmax = pos + K, p0 = s * SP;                      // positions 0..Lmax-1 hold keys and values
    if (p0 >= Lmax) return;
    const int pend = min(p0 + SP, Lmax), nch = (pend - p0 + AS_CP - 1) / AS_CP;
    const half* Kp = kc + (size_t) g * ctx * 256;
    const half* Vp = vc + (size_t) g * ctx * 256;
    // chunk c into buffer b, positions lo <= p < hi: 16-byte pieces; values past the step are zeroed (their exponentials are 0, and
    // 0 * 0 adds nothing).  Positions before the step's are final, so the first chunks request them before waiting for attn_prep.
#define AS_LOADR(c, b, lo, hi) for (int i = tid; i < AS_CP * 32; i += AS_NT) { const int r = i >> 5, q = i & 31, p = p0 + (c) * AS_CP + r; \
        half* sk = sK0 + (b) * AS_CP * AS_KS + r * AS_KS + q * 8; half* sv = sV0 + (b) * AS_CP * 256 + r * 256 + q * 8; \
        if (p >= (lo) && p < (hi)) { if (p < pend) { as_copy16(sk, Kp + (size_t) p * 256 + q * 8); as_copy16(sv, Vp + (size_t) p * 256 + q * 8); } \
        else *(uint4*) sv = make_uint4(0, 0, 0, 0); } }
#define AS_LOAD(c, b) AS_LOADR(c, b, 0, 1 << 30)
    AS_LOADR(0, 0, 0, pos)
    if (NB == 2 && nch > 1) AS_LOADR(1, 1, 0, pos)
    pdl_wait();
    const int pg = lane & 7, dq = lane >> 3;                    // scores: positions pg + 8 i, dimensions 64 dq ..
    const int vd = 2 * (tid & 127), vh = tid >> 7;              // values: dimensions vd, vd + 1; positions 16 vh .. 16 vh + 15
    for (int t0 = 0; t0 < K; t0 += AS_TT) {
        const int nt = min(AS_TT, K - t0), np = nt * AS_HB;
        __syncthreads();                                        // the previous pass is done with shared memory
        const int lo = t0 ? 0 : pos;                            // the first pass requested the earlier positions already
        AS_LOADR(0, 0, lo, 1 << 30) as_commit();
        if (NB == 2) { if (nch > 1) AS_LOADR(1, 1, lo, 1 << 30) as_commit(); }
        for (int i = tid; i < np * 64; i += AS_NT) ((float4*) sQ)[i] = ((const float4*) Q)[((size_t) (t0 + i / (AS_HB * 64)) * 24 + hb) * 64 + i % (AS_HB * 64)];
        float mrun[NU], lrun[NU], acc[AS_TT * AS_HB][2];
#pragma unroll
        for (int u = 0; u < NU; ++u) { mrun[u] = -1e30f; lrun[u] = 0.0f; }
#pragma unroll
        for (int q = 0; q < AS_TT * AS_HB; ++q) acc[q][0] = acc[q][1] = 0.0f;
        for (int c = 0; c < nch; ++c) {
            const int b = NB == 2 ? (c & 1) : 0, pc = p0 + c * AS_CP;
            const half* sK = sK0 + b * AS_CP * AS_KS;
            const half* sV = sV0 + b * AS_CP * 256;
            if (NB == 2) as_wait<1>(); else as_wait<0>();
            __syncthreads();                                    // chunk c (and the queries) are in shared memory
            {                                                   // scores and the online softmax of this warp's pairs
                float sc[NU][4];
#pragma unroll
                for (int u = 0; u < NU; ++u) sc[u][0] = sc[u][1] = sc[u][2] = sc[u][3] = 0.0f;
#pragma unroll 2
                for (int d8 = 0; d8 < 8; ++d8) {
                    const int d = dq * 64 + d8 * 8;
                    float kf[4][8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) h8_to_f(*(const uint4*) (sK + (pg + 8 * i) * AS_KS + d), kf[i]);
#pragma unroll
                    for (int u = 0; u < NU; ++u) {
                        const int q = warp + 8 * u;
                        if (q < np) {
                            const float4 qa = *(const float4*) &sQ[q * 256 + d], qb = *(const float4*) &sQ[q * 256 + d + 4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float x = sc[u][i];
                                x = fmaf(qa.x, kf[i][0], x); x = fmaf(qa.y, kf[i][1], x); x = fmaf(qa.z, kf[i][2], x); x = fmaf(qa.w, kf[i][3], x);
                                x = fmaf(qb.x, kf[i][4], x); x = fmaf(qb.y, kf[i][5], x); x = fmaf(qb.z, kf[i][6], x); x = fmaf(qb.w, kf[i][7], x);
                                sc[u][i] = x;
                            }
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < NU; ++u) {
                    const int q = warp + 8 * u;
                    if (q < np) {
                        float x[4], cm = -1e30f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {           // quarters: (dq 0 + dq 1) + (dq 2 + dq 3), the same in every lane
                            float y = sc[u][i];
                            y += __shfl_xor_sync(0xFFFFFFFFu, y, 8);
                            y += __shfl_xor_sync(0xFFFFFFFFu, y, 16);
                            const int p = pc + pg + 8 * i;
                            x[i] = (p < pend && p <= pos + t0 + q / AS_HB) ? y * 0.0625f : -1e30f;
                            cm = fmaxf(cm, x[i]);
                        }
#pragma unroll
                        for (int o = 1; o < 8; o <<= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, o));
                        const float mn = fmaxf(mrun[u], cm), r = expf(mrun[u] - mn);
                        float l = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float e = x[i] > -1e29f ? expf(x[i] - mn) : 0.0f;
                            l += e;
                            if (dq == 0) sS[q * AS_CP + pg + 8 * i] = e;
                        }
#pragma unroll
                        for (int o = 1; o < 8; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
                        mrun[u] = mn; lrun[u] = lrun[u] * r + l;
                        if (lane == 0) sC[q] = r;
                    }
                }
            }
            __syncthreads();                                    // exponentials and rescales visible
#pragma unroll
            for (int q = 0; q < AS_TT * AS_HB; ++q) if (q < np) { const float r = sC[q]; acc[q][0] *= r; acc[q][1] *= r; }
#pragma unroll 2
            for (int pp = 16 * vh; pp < 16 * vh + 16; pp += 4) {
                float2 v[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = __half22float2(*(const __half2*) &sV[(pp + u) * 256 + vd]);
#pragma unroll
                for (int q = 0; q < AS_TT * AS_HB; ++q) if (q < np) {
                    const float4 e = *(const float4*) &sS[q * AS_CP + pp];
                    float x0 = acc[q][0], x1 = acc[q][1];
                    x0 = fmaf(e.x, v[0].x, x0); x1 = fmaf(e.x, v[0].y, x1);
                    x0 = fmaf(e.y, v[1].x, x0); x1 = fmaf(e.y, v[1].y, x1);
                    x0 = fmaf(e.z, v[2].x, x0); x1 = fmaf(e.z, v[2].y, x1);
                    x0 = fmaf(e.w, v[3].x, x0); x1 = fmaf(e.w, v[3].y, x1);
                    acc[q][0] = x0; acc[q][1] = x1;
                }
            }
            __syncthreads();                                    // buffer b, the exponentials and the rescales are free
            if (NB == 2) { if (c + 2 < nch) AS_LOAD(c + 2, b) as_commit(); }
            else if (c + 1 < nch) { AS_LOAD(c + 1, 0) as_commit(); }
        }
        // results: the second half of the positions is added to the first through shared memory (the tile buffers are free)
        as_wait<0>();
        float* sH = (float*) sK0;                               // [pair][256]
        if (vh == 1) {
#pragma unroll
            for (int q = 0; q < AS_TT * AS_HB; ++q) if (q < np) *(float2*) &sH[q * 256 + vd] = make_float2(acc[q][0], acc[q][1]);
        }
#pragma unroll
        for (int u = 0; u < NU; ++u) { const int q = warp + 8 * u; if (q < np && lane == 0) ml[((size_t) (t0 + q / AS_HB) * 24 + hb + q % AS_HB) * smax + s] = make_float2(mrun[u], lrun[u]); }
        __syncthreads();
        if (vh == 0) {
#pragma unroll
            for (int q = 0; q < AS_TT * AS_HB; ++q) if (q < np) {
                const float2 h = *(const float2*) &sH[q * 256 + vd];
                *(float2*) &part[(((size_t) (t0 + q / AS_HB) * 24 + hb + q % AS_HB) * smax + s) * 256 + vd] = make_float2(acc[q][0] + h.x, acc[q][1] + h.y);
            }
        }
    }
#undef AS_LOAD
#undef AS_LOADR
}

__device__ __forceinline__ void ldsm_x4(u32 (&r)[4], const void* p) {
    const u32 a = (u32) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(u32 (&r)[4], const void* p) {
    const u32 a = (u32) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const u32 (&a)[4], const u32 b0, const u32 b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
__device__ __forceinline__ u32 pack_h2(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const u32*) &h; }
// narrow steps (K <= 8) on tensor cores: the same splits and outputs as attn_split_kernel (prep mode 4 combines them), with the
// products on FP16 tensor cores at about FP32 accuracy: queries and probabilities are split into an FP16 high part and an FP16
// remainder (q = hi + lo to ~22 bits; keys and values are FP16 already), each multiplied separately, accumulating in FP32.
// Block (kv head, split) = 4 warps, all 6 query heads of the kv head and up to 4 tokens per pass (pairs = token * 6 + head, padded to
// 8 * NTP).  Chunks of AD_CP = 32 positions, double buffered with cp.async from sm_80.  Team hh (warps hh, hh + 2) owns positions
// 16 hh .. 16 hh + 15 of every chunk with its own online softmax; within a team the warps split the dimensions: each scores half of
// them (S^T = K Q^T, positions x pairs), the halves are added through shared memory in a fixed order, warp hh turns them into
// probabilities, and both accumulate O^T = V^T P^T for their half of the output dimensions.  The two teams' states are merged at the
// end of the split.  Every (token, head) pair is evaluated alike whatever the other pairs of the step are (an MMA output element
// depends only on its row and column; masked positions add exact zeros), so narrow steps stay bit-identical across widths.
// Shared memory rows of 256 halves are XOR-swizzled by 16-byte pieces (piece q of row r at q ^ (r & 7)) for conflict-free ldmatrix.
// KV8 (8-bit cache): chunks are dequantised into one FP16 tile (staged with cp.async from sm_80, see kv8_stage), and queries and
// probabilities are single FP16 values (no remainder products; as in the wide kernel, their rounding is far below the cache's).
static const int AD_NT = 128, AD_CP = 32;
#define AD_SMEM(NTP, NB) ((size_t) 2 * 8 * (NTP) * 256 * 2 + (size_t) (NB) * 2 * AD_CP * 256 * 2 + (size_t) 2 * (NTP) * 32 * 4 * 4 + (size_t) 2 * 2 * 8 * (NTP) * 24 * 2 + (size_t) 2 * 8 * (NTP) * 4 * 2)
// 8-bit cache: one FP16 tile; with NB = 2 (sm_80+) NB raw chunks staged with cp.async in addition
#define AD_SMEM8(NTP, NB) (AD_SMEM(NTP, 1) + ((NB) == 2 ? (size_t) 2 * AD_CP * KV8_ROW : 0))
__device__ __forceinline__ int sw_off(int r, int q) { return r * 256 + ((q ^ (r & 7)) << 3); }   // halves
__device__ __forceinline__ void bar_team(int id) { asm volatile("bar.sync %0, 64;" :: "r"(id) : "memory"); }
// a chunk of keys and values into shared memory (swizzled rows): positions lo <= p < hi of pc .. pc + AD_CP - 1, zero from pend.
// cp.async from sm_80; before, each thread issues all its loads before its stores, so the whole chunk is requested at once.
// (rp, rs): position rp is read from slot rs (draft-tree leaves: a leaf's own key and value lie after the chain's)
template <bool TREE = false>
__device__ __forceinline__ void ad_load(half* sK, half* sV, const half* Kp, const half* Vp, int pc, int pend, int lo, int hi, int tid, int rp = -1, int rs = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int i = tid; i < AD_CP * 32; i += AD_NT) {
        const int r = i >> 5, q = i & 31, p = pc + r, o = sw_off(r, q), ps = TREE && p == rp ? rs : p;
        if (p >= lo && p < hi) {
            if (p < pend) { as_copy16(sK + o, Kp + (size_t) ps * 256 + q * 8); as_copy16(sV + o, Vp + (size_t) ps * 256 + q * 8); }
            else { *(uint4*) (sK + o) = make_uint4(0, 0, 0, 0); *(uint4*) (sV + o) = make_uint4(0, 0, 0, 0); }
        }
    }
#else
    constexpr int U = AD_CP * 32 / AD_NT;
    uint4 rk[U], rv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * AD_NT, r = i >> 5, q = i & 31, p = pc + r, ps = TREE && p == rp ? rs : p;
        rk[u] = rv[u] = make_uint4(0, 0, 0, 0);
        if (p >= lo && p < hi && p < pend) { rk[u] = __ldg((const uint4*) (Kp + (size_t) ps * 256 + q * 8)); rv[u] = __ldg((const uint4*) (Vp + (size_t) ps * 256 + q * 8)); }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * AD_NT, r = i >> 5, q = i & 31, p = pc + r;
        if (p >= lo && p < hi) { *(uint4*) (sK + sw_off(r, q)) = rk[u]; *(uint4*) (sV + sw_off(r, q)) = rv[u]; }
    }
#endif
}
template <int NTP, int NB, bool KV8 = false, bool TREE = false, bool Batch = false>   // KV8: 8-bit cache; TREE: draft-tree steps (leaves from row nc on)
__global__ __launch_bounds__(AD_NT) void attn_dec_kernel(const float* Q, const half* kc, const half* vc, int ctx, int K, int SP, int smax,
                                                         float* part, float2* ml, AttentionPos<Batch> posd, int pos, int pstart, int nc = 1 << 30) {
    constexpr int TT = NTP == 3 ? 4 : NTP, NPP = 8 * NTP;      // tokens per pass, padded pairs
    constexpr bool STG = KV8 && NB == 2;                        // 8-bit cache from sm_80: raw chunks staged, dequantised into one tile
    constexpr int NBT = KV8 ? 1 : NB;                           // FP16 tile buffers
    extern __shared__ __align__(16) half ad_smem[];
    half* sQ = ad_smem;                                         // [hi, lo][NPP][256]
    half* sK0 = sQ + 2 * NPP * 256;                             // [NBT][AD_CP][256]
    half* sV0 = sK0 + NBT * AD_CP * 256;                        // [NBT][AD_CP][256]
    char* sStg = (char*) (sV0 + NBT * AD_CP * 256);             // STG: [NB][AD_CP][KV8_ROW]
    float* sX = (float*) (sStg + (STG ? NB * AD_CP * KV8_ROW : 0));   // [team][NTP][lane][4]: partial scores of the team's second warp
    half* sP = (half*) (sX + 2 * NTP * 32 * 4);                 // [team][hi, lo][NPP][24]: probabilities
    float* sR = (float*) (sP + 2 * 2 * NPP * 24);               // [team][NPP]: rescale of the running output; then [team][NPP][2] (max, sum)
    pdl_launch();
    if constexpr (Batch) {
        const int row = blockIdx.z;
        const size_t off = posd.offset(row, ctx, KV8);
        kc += off;
        vc += off;
        Q += (size_t) row * D_INNER;
        part += (size_t) row * D_INNER * smax;
        ml += (size_t) row * 24 * smax;
        pos = posd.positions[row];
        K = 1;
    } else if (posd) pos = *posd;                                      // uploaded before the step: no kernel of the step writes it
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t4 = lane & 3;
    const int hh = warp & 1, dh = warp >> 1;
    const int Lmax = pos + K, p0 = s * SP;
    if (p0 >= Lmax) return;
    const int pend = min(p0 + SP, Lmax), nch = (pend - p0 + AD_CP - 1) / AD_CP;
    const half* Kp = kc + (size_t) g * ctx * 256;
    const half* Vp = vc + (size_t) g * ctx * 256;
    const KV8p k8 = kv8_at(kc, g, ctx), v8 = kv8_at(vc, g, ctx);
#define AD_LOADR(c, b, lo, hi) { if constexpr (STG) kv8_stage<AD_NT, AD_CP, TREE>(sStg + (b) * AD_CP * KV8_ROW, k8, v8, p0 + (c) * AD_CP, pend, lo, hi, tid, rp, rs); \
        else if constexpr (KV8) kv8_load_direct<AD_NT, AD_CP, true, TREE>(sK0, sV0, k8, v8, p0 + (c) * AD_CP, pend, lo, hi, tid, rp, rs); \
        else ad_load<TREE>(sK0 + (b) * AD_CP * 256, sV0 + (b) * AD_CP * 256, Kp, Vp, p0 + (c) * AD_CP, pend, lo, hi, tid, rp, rs); }
    if (!TREE) nc = 1 << 30;
    int rp = -1, rs = 0;
    AD_LOADR(0, 0, 0, pos)                                      // positions before the step's are final: requested before waiting
    if (NB == 2 && nch > 1) AD_LOADR(1, 1, 0, pos)
    pdl_wait();
    // draft trees: rows from nc on are leaves, one pass each: leaf j = t0 - nc sits at position pos + j + 1, its key and value in slot pos + t0
    for (int t0 = 0; t0 < K; t0 = t0 < nc ? min(t0 + TT, min(nc, K)) : t0 + 1) {
        const int nt = t0 < nc ? min(TT, min(nc, K) - t0) : 1, np = nt * 6;
        if (t0 >= nc) { rp = pos + t0 - nc + 1; rs = pos + t0; }
        __syncthreads();                                        // the previous pass is done with shared memory
        const int lo = t0 ? 0 : pos;
        AD_LOADR(0, 0, lo, 1 << 30)
        as_commit();
        if (NB == 2) { if (nch > 1) AD_LOADR(1, 1, lo, 1 << 30) as_commit(); }
        for (int i = tid; i < NPP * 32; i += AD_NT) {            // queries: high and low FP16 parts, 8 dimensions per piece
            const int j = i >> 5, q = i & 31;
            float4 a = make_float4(0, 0, 0, 0), b = a;
            if (j < np) { const float4* src = (const float4*) &Q[((size_t) (t0 + j / 6) * 24 + g * 6 + j % 6) * 256 + q * 8]; a = src[0]; b = src[1]; }
            const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
            u32 hw[4], lw[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const __half2 h2 = __floats2half2_rn(v[2 * e], v[2 * e + 1]);
                const float2 hf = __half22float2(h2);
                const __half2 l2 = __floats2half2_rn(v[2 * e] - hf.x, v[2 * e + 1] - hf.y);
                hw[e] = *(const u32*) &h2; lw[e] = *(const u32*) &l2;
            }
            *(uint4*) (sQ + sw_off(j, q)) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *(uint4*) (sQ + NPP * 256 + sw_off(j, q)) = make_uint4(lw[0], lw[1], lw[2], lw[3]);
        }
        float o[8][NTP][4];                                     // O^T: dims 128 dh + 16 mt + (gq, gq + 8) x pairs 8 n + 2 t4 + (0, 1)
#pragma unroll
        for (int mt = 0; mt < 8; ++mt)
#pragma unroll
            for (int n = 0; n < NTP; ++n) o[mt][n][0] = o[mt][n][1] = o[mt][n][2] = o[mt][n][3] = 0.0f;
        float mrun[NTP][2], lrun[NTP][2];                       // warp hh of the team: pairs 8 n + 2 t4 + e
#pragma unroll
        for (int n = 0; n < NTP; ++n) { mrun[n][0] = mrun[n][1] = -1e30f; lrun[n][0] = lrun[n][1] = 0.0f; }
        for (int c = 0; c < nch; ++c) {
            const int b = NB == 2 ? (c & 1) : 0, pc = p0 + c * AD_CP + 16 * hh;
            const half* sK = sK0 + (KV8 ? 0 : b) * AD_CP * 256;
            const half* sV = sV0 + (KV8 ? 0 : b) * AD_CP * 256;
            if (NB == 2) as_wait<1>(); else as_wait<0>();
            __syncthreads();                                    // chunk c (and the queries) are in shared memory
            if constexpr (STG) {                                // staged chunk c -> the FP16 tile; then its staging buffer is refilled
                kv8_convert<AD_NT, AD_CP, true>(sStg + b * AD_CP * KV8_ROW, sK0, sV0, p0 + c * AD_CP, pend, tid);
                __syncthreads();
                if (c + 2 < nch) AD_LOADR(c + 2, b, 0, 1 << 30)
                as_commit();
            }
            float sc[NTP][4];
            {
                float sh[NTP][4], sl[NTP][4];
#pragma unroll
                for (int n = 0; n < NTP; ++n)
#pragma unroll
                    for (int f = 0; f < 4; ++f) sh[n][f] = sl[n][f] = 0.0f;
                const int r = 16 * hh + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const int q0 = dh * 16 + ks * 2;            // 16-byte piece of the first k-step
                    u32 a0[4], a1[4];
                    ldsm_x4(a0, sK + sw_off(r, q0 + (lane >> 4)));
                    ldsm_x4(a1, sK + sw_off(r, q0 + 2 + (lane >> 4)));
#pragma unroll
                    for (int n = 0; n < NTP; ++n) {
                        u32 bh[4], bl[4];
                        const int j = n * 8 + (lane & 7);
                        ldsm_x4(bh, sQ + sw_off(j, q0 + (lane >> 3)));
                        mma_f16(sh[n], a0, bh[0], bh[1]); mma_f16(sh[n], a1, bh[2], bh[3]);
                        if constexpr (!KV8) {                   // 8-bit cache: FP16 queries (their error is far below the keys')
                            ldsm_x4(bl, sQ + NPP * 256 + sw_off(j, q0 + (lane >> 3)));
                            mma_f16(sl[n], a0, bl[0], bl[1]); mma_f16(sl[n], a1, bl[2], bl[3]);
                        }
                    }
                }
#pragma unroll
                for (int n = 0; n < NTP; ++n)
#pragma unroll
                    for (int f = 0; f < 4; ++f) sc[n][f] = sh[n][f] + sl[n][f];
            }
            if (dh == 1) {
#pragma unroll
                for (int n = 0; n < NTP; ++n) *(float4*) &sX[((hh * NTP + n) * 32 + lane) * 4] = make_float4(sc[n][0], sc[n][1], sc[n][2], sc[n][3]);
            }
            bar_team(1 + hh);
            if (dh == 0) {                                      // scores of the team's 16 positions, online softmax, probabilities
#pragma unroll
                for (int n = 0; n < NTP; ++n) {
                    const float4 x2 = *(const float4*) &sX[((hh * NTP + n) * 32 + lane) * 4];
                    const float xs[4] = { x2.x, x2.y, x2.z, x2.w };
#pragma unroll
                    for (int e = 0; e < 2; ++e) {               // pair j = 8 n + 2 t4 + e; positions pc + gq, pc + gq + 8
                        const int j = 8 * n + 2 * t4 + e, last = t0 < nc ? pos + t0 + j / 6 : rp;
                        float x[2];
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int p = pc + gq + 8 * u;
                            x[u] = (j < np && p < pend && p <= last && p >= pstart) ? (sc[n][2 * u + e] + xs[2 * u + e]) * 0.0625f : -1e30f;
                        }
                        float cm = fmaxf(x[0], x[1]);
                        cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 4)); cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 8)); cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 16));
                        const float mn = fmaxf(mrun[n][e], cm), rs = expf(mrun[n][e] - mn);
                        float pr[2], l = 0.0f;
#pragma unroll
                        for (int u = 0; u < 2; ++u) { pr[u] = x[u] > -1e29f ? expf(x[u] - mn) : 0.0f; l += pr[u]; }
                        l += __shfl_xor_sync(0xFFFFFFFFu, l, 4); l += __shfl_xor_sync(0xFFFFFFFFu, l, 8); l += __shfl_xor_sync(0xFFFFFFFFu, l, 16);
                        mrun[n][e] = mn; lrun[n][e] = lrun[n][e] * rs + l;
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const half ph = __float2half_rn(pr[u]);
                            const half pl = __float2half_rn(pr[u] - __half2float(ph));
                            sP[((hh * 2 + 0) * NPP + j) * 24 + gq + 8 * u] = ph;
                            sP[((hh * 2 + 1) * NPP + j) * 24 + gq + 8 * u] = pl;
                        }
                        if (gq == 0) sR[hh * NPP + j] = rs;
                    }
                }
            }
            bar_team(1 + hh);
            {                                                   // O^T += V^T P^T for dims 128 dh .., positions of the team
                u32 bp[NTP][4];
#pragma unroll
                for (int n = 0; n < NTP; ++n) {
                    const int j = n * 8 + (lane & 7);
                    ldsm_x4(bp[n], sP + ((hh * 2 + (lane >> 4)) * NPP + j) * 24 + ((lane >> 3) & 1) * 8);
                    const float r0 = sR[hh * NPP + n * 8 + 2 * t4], r1 = sR[hh * NPP + n * 8 + 2 * t4 + 1];
#pragma unroll
                    for (int mt = 0; mt < 8; ++mt) { o[mt][n][0] *= r0; o[mt][n][1] *= r1; o[mt][n][2] *= r0; o[mt][n][3] *= r1; }
                }
                const int rv = 16 * hh + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    u32 av[4];
                    ldsm_x4_t(av, sV + sw_off(rv, dh * 16 + mt * 2 + ((lane >> 3) & 1)));
#pragma unroll
                    for (int n = 0; n < NTP; ++n) { mma_f16(o[mt][n], av, bp[n][0], bp[n][1]); if constexpr (!KV8) mma_f16(o[mt][n], av, bp[n][2], bp[n][3]); }
                }
            }
            __syncthreads();                                    // buffer b, the probabilities and the rescales are free
            if constexpr (!STG) {
                if (NB == 2) { if (c + 2 < nch) AD_LOADR(c + 2, b, 0, 1 << 30) as_commit(); }
                else if (c + 1 < nch) { AD_LOADR(c + 1, 0, 0, 1 << 30) as_commit(); }
            }
        }
        // merge the teams: team 1's state through shared memory (the tile buffers are free), team 0 writes the split's results
        as_wait<0>();
        float* sO = (float*) sK0;                               // [NPP][256]
        float* sML = sR;                                        // [team][NPP][2]
        if (dh == 0 && gq == 0) {
#pragma unroll
            for (int n = 0; n < NTP; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) *(float2*) &sML[(hh * NPP + 8 * n + 2 * t4 + e) * 2] = make_float2(mrun[n][e], lrun[n][e]);
        }
        __syncthreads();                                        // (also: every warp is done with the last chunk's buffers)
        if (hh == 1) {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                for (int n = 0; n < NTP; ++n) {
                    const int d = dh * 128 + mt * 16 + gq, j = n * 8 + 2 * t4;
                    sO[j * 256 + d] = o[mt][n][0]; sO[(j + 1) * 256 + d] = o[mt][n][1];
                    sO[j * 256 + d + 8] = o[mt][n][2]; sO[(j + 1) * 256 + d + 8] = o[mt][n][3];
                }
        }
        __syncthreads();
        if (hh == 0) {
#pragma unroll
            for (int n = 0; n < NTP; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = n * 8 + 2 * t4 + e;
                    if (j >= np) continue;
                    const float2 a = *(const float2*) &sML[j * 2], b2 = *(const float2*) &sML[(NPP + j) * 2];
                    const float M = fmaxf(a.x, b2.x), w0 = expf(a.x - M), w1 = expf(b2.x - M);
                    const size_t row = ((size_t) (t0 + j / 6) * 24 + g * 6 + j % 6) * smax + s;
#pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        const int d = dh * 128 + mt * 16 + gq;
                        part[row * 256 + d] = o[mt][n][e] * w0 + sO[j * 256 + d] * w1;
                        part[row * 256 + d + 8] = o[mt][n][2 + e] * w0 + sO[j * 256 + d + 8] * w1;
                    }
                    if (dh == 0 && gq == 0) ml[row] = make_float2(M, a.y * w0 + b2.y * w1);
                }
        }
    }
#undef AD_LOADR
}

// L2 prefetch of the start of the next matrix of a narrow step, launched on a side branch of the step's graph as soon as the
// previous matrix is done, so that the memory streams weights while the small kernels between the two run.  Order: the j-th group
// of every column partition of the first wave of blocks, for all row chunks (28 KB each: the 7 words of 1024 rows), j = 0, 1, ...
struct L2Pf { const char* w; int chunks, G, parts, P1, nseg, j0; };      // j0: first group (narrow K <= 2 matmuls load group 0 themselves)
__global__ void l2pf_kernel(const L2Pf f) {
    const int n = gridDim.x * blockDim.x;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < f.nseg; s += n) {
        const int c = s % f.chunks, p = (s / f.chunks) % f.P1, j = f.j0 + s / (f.chunks * f.P1);
        const int g0 = (int) ((long long) p * f.G / f.parts), g1 = (int) ((long long) (p + 1) * f.G / f.parts);
        if (g0 + j >= g1) continue;
        const char* a = f.w + ((size_t) c * f.G + g0 + j) * 7 * CH * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a), "r"(7 * CH * 4) : "memory");
#else
        for (int o = 0; o < 7 * CH * 4; o += 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(a + o));
#endif
    }
}

// packed argmax: key = (order-preserving value bits) << 32 | (~index), so ties keep the lowest index; one atomic per warp
__global__ void argmax_kernel(const float* y, int yrows, int n, ssq_t* out) {
    const int k = blockIdx.y;
    float bv = -1e38f; int bi = 0x7fffffff;
    pdl_launch();
    pdl_wait();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float v = y[(size_t) k * yrows + i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    // reduce inside the warp
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xFFFFFFFFu, bv, o); const int i2 = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    if ((threadIdx.x & 31) == 0) {
        const u32 b = (u32) __float_as_int(bv);
        const u32 ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        const ssq_t key = ((ssq_t) ord << 32) | (ssq_t) (u32) (~(u32) bi);
        atomicMax(out + k, key);
    }
}

// ---------------------------------------------------------------------------------------------
// plain float helpers used by the MTP head (single token)
// ---------------------------------------------------------------------------------------------
__global__ void norm_store_kernel(const float* x, const ssq_t* ssq, const float* w, float* dst, int n, int stride) {
    const int k = blockIdx.y;
    pdl_launch();
    pdl_wait();
    const float ir = ssq_rms_inv(ssq[k], n);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[(size_t) k * stride + i] = x[(size_t) k * n + i] * ir * w[i];
}
// y = a (+ b): RMS norm of y into dst, y itself into sum_out, its sum of squares into slot; one block per token, one launch
__global__ __launch_bounds__(512) void norm_kernel(const float* a, const float* b, float* sum_out, const float* w, float* dst, ssq_t* slot, int n, int stride) {
    __shared__ float part[16];
    const int k = blockIdx.x, tid = threadIdx.x;
    float v[10], acc = 0;                                       // n = 5120
#pragma unroll
    for (int i = 0; i < 10; ++i) { const size_t e = (size_t) k * n + tid + 512 * i; v[i] = a[e] + (b ? b[e] : 0.0f); acc += v[i] * v[i]; if (sum_out) sum_out[e] = v[i]; }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) part[tid >> 5] = acc;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < 16; ++i) t += part[i];
    const float ir = 1.0f / sqrtf(t / n + 1e-6f);
#pragma unroll
    for (int i = 0; i < 10; ++i) dst[(size_t) k * stride + tid + 512 * i] = v[i] * ir * w[tid + 512 * i];
    if (tid == 0 && slot) slot[k] = (ssq_t) llrint((double) t * 65536.0);
}
__global__ void swiglu_kernel(const float* g, const float* u, float* out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = silu_f(g[i]) * u[i];
}
// Q4_0 matrix-vector for T tokens per block: nib [nblk][4][R] words, scale [nblk][R] fp16; x [k][C], y [k][ystride]; rows r0..r0+nr.
// A block owns 64 rows x 8 column parts, and each thread requests two 32-weight blocks at a time, to keep the memory system busy.
// wide steps: attention on FP16 tensor cores.  Block = (query head, 16 tokens), 4 warps; K/V chunks of 32 positions are staged in
// shared memory.  Warp w scores positions 8w..8w+7 of a chunk against all 16 tokens, the softmax is evaluated online across the warps,
// and warp w accumulates output dimensions 64w..64w+63.  Queries and probabilities are rounded to FP16 (as in the fork's kernels).

static const int AW_T = 16, AW_P = 32, AW_S = 256 + 8;          // tokens per block, positions per chunk, padded row (halves)
__global__ __launch_bounds__(128) void attn_wide_kernel(const float* Q, const float* gate, const half* kc, const half* vc, int ctx, int pos, float* out, int K) {
    __shared__ __align__(16) half sQ[AW_T][AW_S];
    __shared__ __align__(16) half sK[AW_P][AW_S];
    __shared__ __align__(16) half sV[AW_P][AW_S];
    __shared__ __align__(16) half sP[AW_T][AW_P + 8];
    __shared__ float smax[4][AW_T], ssum[4][AW_T];
    const int h = blockIdx.x, k0 = blockIdx.y * AW_T, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int kvh = h / 6, nt = min(AW_T, K - k0);
    const half* Kp = kc + (size_t) kvh * ctx * 256;
    const half* Vp = vc + (size_t) kvh * ctx * 256;
    for (int i = tid; i < AW_T * 128; i += 128) {                // queries as FP16 (rows of absent tokens are zero)
        const int r = i >> 7, c = (i & 127) * 2;
        float2 v = make_float2(0, 0);
        if (r < nt) v = *(const float2*) &Q[((size_t) (k0 + r) * 24 + h) * 256 + c];
        *(__half2*) &sQ[r][c] = __floats2half2_rn(v.x, v.y);
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m_[2] = { -1e30f, -1e30f }, l_[2] = { 0.0f, 0.0f };      // rows g and g + 8
    const int L = pos + k0 + nt;                                 // positions 0..L-1 are visible to some token of the block
    for (int c0 = 0; c0 < L; c0 += AW_P) {
        __syncthreads();
        for (int i = tid; i < AW_P * 32; i += 128) {             // 16-byte pieces of K and V rows (zero past L)
            const int r = i >> 5, c = (i & 31) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (c0 + r < L) { kv = *(const uint4*) &Kp[(size_t) (c0 + r) * 256 + c]; vv = *(const uint4*) &Vp[(size_t) (c0 + r) * 256 + c]; }
            *(uint4*) &sK[r][c] = kv; *(uint4*) &sV[r][c] = vv;
        }
        __syncthreads();
        float sc[4] = { 0, 0, 0, 0 };                            // scores: rows g, g + 8; positions 8w + 2 t4 + (0, 1)
#pragma unroll
        for (int ks = 0; ks < 16; ks += 2) {
            u32 a0[4], a1[4], b[4];
            ldsm_x4(a0, &sQ[lane & 15][ks * 16 + (lane >> 4) * 8]);
            ldsm_x4(a1, &sQ[lane & 15][(ks + 1) * 16 + (lane >> 4) * 8]);
            ldsm_x4(b, &sK[8 * w + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
            mma_f16(sc, a0, b[0], b[1]);
            mma_f16(sc, a1, b[2], b[3]);
        }
        float pm[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int tok = k0 + g + 8 * u;
#pragma unroll
            for (int v = 0; v < 2; ++v) { const int pp = c0 + 8 * w + 2 * t4 + v; sc[2 * u + v] = pp <= pos + tok ? sc[2 * u + v] * 0.0625f : -1e30f; }
            pm[u] = fmaxf(sc[2 * u], sc[2 * u + 1]);
            pm[u] = fmaxf(pm[u], __shfl_xor_sync(0xFFFFFFFFu, pm[u], 1)); pm[u] = fmaxf(pm[u], __shfl_xor_sync(0xFFFFFFFFu, pm[u], 2));
        }
        if (t4 == 0) { smax[w][g] = pm[0]; smax[w][g + 8] = pm[1]; }
        __syncthreads();
        float al[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int r = g + 8 * u;
            const float cm = fmaxf(fmaxf(smax[0][r], smax[1][r]), fmaxf(smax[2][r], smax[3][r])), nm = fmaxf(m_[u], cm);
            al[u] = expf(m_[u] - nm); m_[u] = nm;
            const float p0 = expf(sc[2 * u] - nm), p1 = expf(sc[2 * u + 1] - nm);
            *(__half2*) &sP[r][8 * w + 2 * t4] = __floats2half2_rn(p0, p1);
            float ps = p0 + p1; ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1); ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2);
            if (t4 == 0) ssum[w][r] = ps;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) { o[j][0] *= al[0]; o[j][1] *= al[0]; o[j][2] *= al[1]; o[j][3] *= al[1]; }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) { const int r = g + 8 * u; l_[u] = l_[u] * al[u] + ssum[0][r] + ssum[1][r] + ssum[2][r] + ssum[3][r]; }
#pragma unroll
        for (int kk = 0; kk < AW_P / 16; ++kk) {
            u32 a[4];
            ldsm_x4(a, &sP[lane & 15][kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                u32 b[4];
                ldsm_x4_t(b, &sV[kk * 16 + (lane & 15)][64 * w + 8 * j + (lane >> 4) * 8]);
                mma_f16(o[j], a, b[0], b[1]);
                mma_f16(o[j + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = g + 8 * u;
        if (r >= nt) continue;
        const int k = k0 + r;
        const float il = 1.0f / l_[u];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int d = h * 256 + 64 * w + 8 * j + 2 * t4 + v;
                out[(size_t) k * D_INNER + d] = o[j][2 * u + v] * il * gate[(size_t) k * D_INNER + d];
            }
    }
}
// wide steps, the query heads of a kv head together (GQA): block = (kv head, HPB of its 6 query heads, 16 tokens, split of the
// positions), warp w = query head h0 + w for the block's 16 tokens.  K/V chunks of AW2_CP positions are staged in shared memory once for
// the HPB heads (double buffered with cp.async from sm_80), so each key and value is read by 128 / 16 * 6 / HPB blocks of a step
// instead of 48.  Each warp keeps its rows' online softmax and output in registers (probabilities go from the score accumulators
// straight into the A operand of P V).  Queries and probabilities are rounded to FP16 as in attn_wide_kernel.  With S > 1 splits the
// blocks leave (max, sum, unnormalised output) per split and attn_wide_combine merges them in order.
static const int AW2_CP = 16;
#define AW2_SMEM(HPB) ((size_t) ((HPB) * 16 + 4 * AW2_CP) * AW_S * 2)
// 8-bit cache: from sm_80 one FP16 tile plus two staged raw chunks; before, two FP16 tiles loaded directly (as AW2_SMEM)
#define AW2_SMEM8(HPB, ASYNC) ((ASYNC) ? (size_t) ((HPB) * 16 + 2 * AW2_CP) * AW_S * 2 + (size_t) 2 * AW2_CP * KV8_ROW : AW2_SMEM(HPB))
// a chunk of keys and values (positions pc .., zero from pe) into padded rows of shared memory; as ad_load before sm_80
template <int NT>
__device__ __forceinline__ void aw2_load(half* sK, half* sV, const half* Kp, const half* Vp, int pc, int pe, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int i = tid; i < AW2_CP * 32; i += NT) {
        const int r = i >> 5, q = (i & 31) * 8, p = pc + r;
        if (p < pe) { as_copy16(sK + r * AW_S + q, Kp + (size_t) p * 256 + q); as_copy16(sV + r * AW_S + q, Vp + (size_t) p * 256 + q); }
        else { *(uint4*) (sK + r * AW_S + q) = make_uint4(0, 0, 0, 0); *(uint4*) (sV + r * AW_S + q) = make_uint4(0, 0, 0, 0); }
    }
#else
    constexpr int U = (AW2_CP * 32 + NT - 1) / NT;
    uint4 rk[U], rv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = (i & 31) * 8, p = pc + r;
        rk[u] = rv[u] = make_uint4(0, 0, 0, 0);
        if (i < AW2_CP * 32 && p < pe) { rk[u] = __ldg((const uint4*) (Kp + (size_t) p * 256 + q)); rv[u] = __ldg((const uint4*) (Vp + (size_t) p * 256 + q)); }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int i = tid + u * NT, r = i >> 5, q = (i & 31) * 8;
        if (i < AW2_CP * 32) { *(uint4*) (sK + r * AW_S + q) = rk[u]; *(uint4*) (sV + r * AW_S + q) = rv[u]; }
    }
#endif
}
template <int HPB, bool KV8 = false>
__global__ __launch_bounds__(HPB * 32) void attn_wide2_kernel(const float* Q, const float* gate, const half* kc, const half* vc, int ctx, int pos, float* out, int K,
                                                             int SPW, float* part, float2* pml) {
    constexpr bool STG = KV8 && TR_CPASYNC;                      // 8-bit cache from sm_80: raw chunks staged, dequantised into one tile
    constexpr int NBT = STG ? 1 : 2;                             // FP16 tile buffers
    extern __shared__ __align__(16) half aw2_smem[];
    half* sQ = aw2_smem;                                         // [HPB][16][AW_S]
    half* sK = sQ + HPB * 16 * AW_S;                             // [NBT][AW2_CP][AW_S]
    half* sV = sK + NBT * AW2_CP * AW_S;                         // [NBT][AW2_CP][AW_S]
    char* sStg = (char*) (sV + NBT * AW2_CP * AW_S);             // STG: [2][AW2_CP][KV8_ROW]
    constexpr int NT = HPB * 32, NHG = 6 / HPB;
    const int g = blockIdx.x / NHG, h0 = g * 6 + (blockIdx.x % NHG) * HPB;
    const int k0 = blockIdx.y * 16, s = blockIdx.z, S = gridDim.z, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gq = lane >> 2, t4 = lane & 3;
    const int nt = min(16, K - k0), h = h0 + w;
    const int L = pos + k0 + nt, ps = s * SPW, pe = min(ps + SPW, L);
    if (ps >= L) return;                                         // the combine reads only the splits below L
    const half* Kp = kc + (size_t) g * ctx * 256;
    const half* Vp = vc + (size_t) g * ctx * 256;
    const int nch = (pe - ps + AW2_CP - 1) / AW2_CP;
    const KV8p k8 = kv8_at(kc, g, ctx), v8 = kv8_at(vc, g, ctx);
#define AW2_LOAD(c, b) { if constexpr (STG) kv8_stage<NT, AW2_CP>(sStg + (b) * AW2_CP * KV8_ROW, k8, v8, ps + (c) * AW2_CP, pe, 0, 1 << 30, tid); \
        else if constexpr (KV8) kv8_load_direct<NT, AW2_CP, false>(sK + (b) * AW2_CP * AW_S, sV + (b) * AW2_CP * AW_S, k8, v8, ps + (c) * AW2_CP, pe, 0, 1 << 30, tid); \
        else aw2_load<NT>(sK + (b) * AW2_CP * AW_S, sV + (b) * AW2_CP * AW_S, Kp, Vp, ps + (c) * AW2_CP, pe, tid); }
    AW2_LOAD(0, 0) as_commit();
    if (nch > 1) AW2_LOAD(1, 1)
    as_commit();
    for (int i = tid; i < HPB * 16 * 64; i += NT) {              // queries as FP16 (rows of absent tokens are zero)
        const int hh = i >> 10, r = (i >> 6) & 15, c = (i & 63) * 4;
        float4 v = make_float4(0, 0, 0, 0);
        if (r < nt) v = *(const float4*) &Q[((size_t) (k0 + r) * 24 + h0 + hh) * 256 + c];
        __half2* d = (__half2*) &sQ[(hh * 16 + r) * AW_S + c];
        d[0] = __floats2half2_rn(v.x, v.y); d[1] = __floats2half2_rn(v.z, v.w);
    }
    const half* sQw = sQ + w * 16 * AW_S;
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m_[2] = { -1e30f, -1e30f }, l_[2] = { 0.0f, 0.0f };   // rows gq, gq + 8
    const int kmax0 = pos + k0 + gq, kmax1 = kmax0 + 8;          // last visible position of the two rows
    for (int c = 0; c < nch; ++c) {
        const int b = c & 1, pc = ps + c * AW2_CP;
        as_wait<1>();
        __syncthreads();
        if constexpr (STG) {                                     // staged chunk c -> the FP16 tile; then its staging buffer is refilled
            kv8_convert<NT, AW2_CP, false>(sStg + b * AW2_CP * KV8_ROW, sK, sV, pc, pe, tid);
            __syncthreads();
            if (c + 2 < nch) AW2_LOAD(c + 2, b)
            as_commit();
        }
        const half* sKb = sK + (STG ? 0 : b) * AW2_CP * AW_S;
        const half* sVb = sV + (STG ? 0 : b) * AW2_CP * AW_S;
        float sc[2][2][4];                                       // [position octet][k-step parity][fragment]
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) sc[j][e][0] = sc[j][e][1] = sc[j][e][2] = sc[j][e][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 16; ks += 2) {
            u32 a0[4], a1[4], b0[4], b1[4];
            ldsm_x4(a0, &sQw[(lane & 15) * AW_S + ks * 16 + (lane >> 4) * 8]);
            ldsm_x4(a1, &sQw[(lane & 15) * AW_S + (ks + 1) * 16 + (lane >> 4) * 8]);
            ldsm_x4(b0, &sKb[(lane & 7) * AW_S + ks * 16 + (lane >> 3) * 8]);
            ldsm_x4(b1, &sKb[(8 + (lane & 7)) * AW_S + ks * 16 + (lane >> 3) * 8]);
            mma_f16(sc[0][0], a0, b0[0], b0[1]); mma_f16(sc[0][1], a1, b0[2], b0[3]);
            mma_f16(sc[1][0], a0, b1[0], b1[1]); mma_f16(sc[1][1], a1, b1[2], b1[3]);
        }
        float x[2][4];                                           // [octet][fragment]: rows gq (0, 1), gq + 8 (2, 3)
        const bool edge = pc + AW2_CP - 1 > pos + k0;           // some position of the chunk is masked for some row
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int p = pc + 8 * j + 2 * t4 + (f & 1);
                const float v = (sc[j][0][f] + sc[j][1][f]) * 0.0625f;
                x[j][f] = (!edge || p <= (f < 2 ? kmax0 : kmax1)) ? v : -1e30f;
            }
        u32 pa[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float mx = fmaxf(fmaxf(x[0][2 * u], x[0][2 * u + 1]), fmaxf(x[1][2 * u], x[1][2 * u + 1]));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            const float mn = fmaxf(m_[u], mx), al = expf(m_[u] - mn);
            float p[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) { const float xv = x[q >> 1][2 * u + (q & 1)]; p[q] = xv > -1e29f ? expf(xv - mn) : 0.0f; }
            float ps_ = (p[0] + p[1]) + (p[2] + p[3]);
            ps_ += __shfl_xor_sync(0xFFFFFFFFu, ps_, 1); ps_ += __shfl_xor_sync(0xFFFFFFFFu, ps_, 2);
            l_[u] = l_[u] * al + ps_; m_[u] = mn;
            pa[u] = pack_h2(p[0], p[1]); pa[2 + u] = pack_h2(p[2], p[3]);   // A operand: (row, k 0..7) then (row, k 8..15)
#pragma unroll
            for (int j = 0; j < 32; ++j) { o[j][2 * u] *= al; o[j][2 * u + 1] *= al; }
        }
#pragma unroll
        for (int j = 0; j < 32; j += 2) {
            u32 bv[4];
            ldsm_x4_t(bv, &sVb[(lane & 15) * AW_S + 8 * j + (lane >> 4) * 8]);
            mma_f16(o[j], pa, bv[0], bv[1]);
            mma_f16(o[j + 1], pa, bv[2], bv[3]);
        }
        __syncthreads();                                         // buffer b is free
        if constexpr (!STG) {
            if (c + 2 < nch) AW2_LOAD(c + 2, b)
            as_commit();
        }
    }
#undef AW2_LOAD
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = gq + 8 * u;
        if (r >= nt) continue;
        const int k = k0 + r;
        if (S == 1) {
            const float il = 1.0f / l_[u];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int d = h * 256 + 8 * j + 2 * t4;
                const float2 gt = *(const float2*) &gate[(size_t) k * D_INNER + d];
                *(float2*) &out[(size_t) k * D_INNER + d] = make_float2(o[j][2 * u] * il * gt.x, o[j][2 * u + 1] * il * gt.y);
            }
        } else {
            const size_t row = ((size_t) k * 24 + h) * S + s;
#pragma unroll
            for (int j = 0; j < 32; ++j) *(float2*) &part[row * 256 + 8 * j + 2 * t4] = make_float2(o[j][2 * u], o[j][2 * u + 1]);
            if (t4 == 0) pml[row] = make_float2(m_[u], l_[u]);
        }
    }
}
// the S splits of attn_wide2_kernel merged in order (those below the positions of the token's block of 16), times the gate
__global__ __launch_bounds__(256) void attn_wide_combine(const float* part, const float2* pml, const float* gate, float* out, int pos, int K, int SPW, int S) {
    const int h = blockIdx.x, k = blockIdx.y, d = threadIdx.x;
    const int Lb = pos + min(K, (k / 16 + 1) * 16), Sk = min(S, (Lb + SPW - 1) / SPW);
    const size_t r0 = ((size_t) k * 24 + h) * S;
    float M = -1e30f;
    for (int q = 0; q < Sk; ++q) M = fmaxf(M, pml[r0 + q].x);
    float l = 0, o = 0;
    for (int q = 0; q < Sk; ++q) { const float2 st = pml[r0 + q]; const float wq = expf(st.x - M); l += st.y * wq; o += part[(r0 + q) * 256 + d] * wq; }
    out[(size_t) k * D_INNER + h * 256 + d] = o / l * gate[(size_t) k * D_INNER + h * 256 + d];
}
// the splits of a one-token attn_dec_kernel call combined in order (as prep mode 4), times the gate, as floats (MTP head)
__global__ __launch_bounds__(256) void attn_split_combine(const float* part, const float2* ml, const float* gate, float* out, const int* posd, int pos, int SP, int smax) {
    if (posd) pos = *posd;
    const int h = blockIdx.x, d = threadIdx.x, S = (pos + 1 + SP - 1) / SP;
    const size_t r0 = (size_t) h * smax;
    float M = -1e30f;
    for (int q = 0; q < S; ++q) M = fmaxf(M, ml[r0 + q].x);
    float l = 0, o = 0;
    for (int q = 0; q < S; ++q) { const float2 st = ml[r0 + q]; const float wq = expf(st.x - M); l += st.y * wq; o += part[(r0 + q) * 256 + d] * wq; }
    out[h * 256 + d] = o / l * gate[h * 256 + d];
}
template <int T>
__global__ __launch_bounds__(512, 1) void q4mv_kernel(const u32* nib, const half* sc, const float* x, float* y, int R, int r0, int nblk, int ystride, int K) {
    __shared__ float ps[T][8][64];
    const int tid = threadIdx.x, part = tid >> 6, rr = blockIdx.x * 64 + (tid & 63), r = r0 + rr;
    const int k0 = blockIdx.y * T, C = nblk * 32, np = nblk / 8;
    const float4* xf = (const float4*) x;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0;
    for (int b = part * np; b < (part + 1) * np; b += 2) {
        u32 nw[2][4]; float d[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int w = 0; w < 4; ++w) nw[u][w] = nib[((size_t) (b + u) * 4 + w) * R + r];
            d[u] = __half2float(sc[(size_t) (b + u) * R + r]);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float s[T];
#pragma unroll
            for (int t = 0; t < T; ++t) s[t] = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const u32 v = nw[u][w];
                float lo[4], hi[4];
#pragma unroll
                // nibble n -> n - 8 without int -> float conversions (quarter rate): the bits 0x4B0000nn are 2^23 + n, so subtracting
                // 2^23 + 8 is exact (the same values as (float) (n - 8))
                const u32 vl = v & 0x0F0F0F0Fu, vh = (v >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int by = 0; by < 4; ++by) {
                    lo[by] = __int_as_float(__byte_perm(vl, 0x4B000000u, 0x7440 | by)) - 8388616.0f;
                    hi[by] = __int_as_float(__byte_perm(vh, 0x4B000000u, 0x7440 | by)) - 8388616.0f;
                }
#pragma unroll
                for (int t = 0; t < T; ++t) if (T == 1 || k0 + t < K) {
                    const float4* xb = xf + ((size_t) (k0 + t) * C + (size_t) (b + u) * 32) / 4;
                    const float4 xl = xb[w], xh = xb[w + 4];
                    s[t] += lo[0] * xl.x + lo[1] * xl.y + lo[2] * xl.z + lo[3] * xl.w + hi[0] * xh.x + hi[1] * xh.y + hi[2] * xh.z + hi[3] * xh.w;
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += s[t] * d[u];
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) ps[t][part][tid & 63] = acc[t];
    __syncthreads();
    if (tid < 64) {
#pragma unroll
        for (int t = 0; t < T; ++t) if (k0 + t < K) { float a = 0; for (int p = 0; p < 8; ++p) a += ps[t][p][tid]; y[(size_t) (k0 + t) * ystride + rr] = a; }
    }
}

// ---------------------------------------------------------------------------------------------
// narrow steps of 2..8 tokens (MTP verification) on INT8 tensor cores.  Every thread decodes whole rows exactly as mvm_kernel does and
// puts the digit words of one sub-block in a small per-warp staging area, from which the warp reloads them as mma fragments (ldmatrix):
// a fragment is 16 rows x one 32-element sub-block, so one product gives the exact integer sums of 16 rows x 8 tokens.  The activation
// record is already in fragment order (words t and t + 4 of a sub-block are the k-slots of lane t of a quad); a block copies the records
// of a window of groups into shared memory once, regrouped so that a lane gets the B fragments of two sub-blocks, and the scales and
// M - sums of its two accumulator columns, with one 128-bit load each.  The per-group float combination is mvm_kernel's, in the same
// order (sum - ss enters through the 1.5 * 2^23 trick: the accumulator starts at M - ss, and F - M is exact), so the results are
// bit-identical to the dp4a kernel, while the work per row hardly grows with the number of tokens.  The column partitions are the K = 1
// ones.  Extra blocks (blockIdx.y < gy) evaluate the F16 gate rows, MMA_GR each, with mvm_kernel's per-row reduction.
// ---------------------------------------------------------------------------------------------
static const int MMA_GR = 1;                                    // gate rows per extra block (TR_MMA_GR)
static const int MMA_GB = 80;                                   // uint4 per group in the activation window: 64 B fragments, 16 scales
__device__ __forceinline__ void mma_s8c(int (&D)[4], const u32 (&Af)[4], const u32 b0, const u32 b1, const int c0, const int c1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %10, %11};"
        : "=r"(D[0]), "=r"(D[1]), "=r"(D[2]), "=r"(D[3]) : "r"(Af[0]), "r"(Af[1]), "r"(Af[2]), "r"(Af[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else                                                           // the same product as four m8n8k16
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(D[0]), "=r"(D[1]) : "r"(Af[0]), "r"(b0), "r"(c0), "r"(c1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(D[2]), "=r"(D[3]) : "r"(Af[1]), "r"(b0), "r"(c0), "r"(c1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[0]), "+r"(D[1]) : "r"(Af[2]), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(D[2]), "+r"(D[3]) : "r"(Af[3]), "r"(b1));
#endif
}
template <int RT, bool GT>
__global__ __launch_bounds__(256, 2) void ref_mma_kernel(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                         const int G, const int parts, const int yrows, const int total, const ssq_t* ssq, const GateArgs ga, const int WG, const int GR) {
    // Only unfused projections use multiple tiles. The gate has a separate
    // launch for batches above eight rows. Each tile keeps the narrow scales.
    const int start = 8 * blockIdx.z;
    const int K = min(8, total - start);
    A += start * G * 128;
    d8 += start * G * 4;
    sa += start * G * 4;
    Y += (size_t) start * parts * yrows;
    if (ssq) ssq += start;
    __shared__ __align__(16) uint4 sD[8][RT][2][2][16];         // [warp][row set][fragment][k half][row]: one sub-block of the warp's rows
    extern __shared__ __align__(16) uint4 sX[];                 // activation window: per group [pair of sub-blocks][token][lane t] B fragments,
                                                                // then [pair][scales, M - sums][lane t] for tokens 2 t, 2 t + 1
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, gq = lane >> 2, tq = lane & 3;
    if (MVM_TRIG == 0) pdl_launch();
    if (GT && (int) blockIdx.y < ga.gy) {
        float* red = (float*) &sD[0][0][0][0][0];               // [token][warp]
        const int r0 = (blockIdx.y * gridDim.x + blockIdx.x) * GR;
        if (r0 >= GATE96) return;
        pdl_wait();
        float ir[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) ir[t] = t < K ? ssq_rms_inv(ssq[t], D_MODEL) : 0.0f;
        for (int row = r0; row < min(r0 + GR, GATE96); ++row) {
            const half* Wg = row < 48 ? ga.wb + (size_t) row * D_MODEL : ga.wa + (size_t) (row - 48) * D_MODEL;
            float acc[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] = 0;
            for (int e = tid; e < D_MODEL; e += 256) {
                const float w = __half2float(Wg[e]), nwe = ga.nw[e];
#pragma unroll
                for (int t = 0; t < 8; ++t) if (t < K) acc[t] += w * (ga.x[(size_t) t * D_MODEL + e] * ir[t] * nwe);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) if (t < K) { const float a = warp_sum(acc[t]); if (lane == 0) red[t * 8 + wp] = a; }
            __syncthreads();
            if (tid < K) { float s = 0; for (int i = 0; i < 8; ++i) s += red[tid * 8 + i]; ga.out[tid * GATE96 + row] = s; }
            __syncthreads();
        }
        if (MVM_TRIG) pdl_launch();
        return;
    }
    const int part = blockIdx.y - (GT ? ga.gy : 0);
    const int g0 = part * G / parts, g1 = (part + 1) * G / parts;        // (32-bit: partitions x groups < 2^15)
    const int rowb = blockIdx.x * 256 * RT, wrow = rowb + wp * 32 * RT;             // rows of this warp: wrow + 32 j + lane
    const u32* Wc = W + (size_t) (rowb / CH) * G * 7 * CH + (wrow % CH) + lane;
    u32 w[RT][7];
    {
        const u32* Wg_ = Wc + (size_t) g0 * 7 * CH;
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int q = 0; q < 7; ++q) w[j][q] = Wg_[q * CH + 32 * j];
    }
    pdl_wait();                                                 // the first weights are requested before the previous kernel is done
    float ir[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) ir[v] = (ssq && 2 * tq + v < K) ? ssq_rms_inv(ssq[2 * tq + v], D_MODEL) : 1.0f;
    float acc[RT][2][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[j][f][p] = 0.0f;
    uint4 (*stg)[2][2][16] = sD[wp];
    for (int x0 = g0; x0 < g1; x0 += WG) {
        const int nw = min(WG, g1 - x0);
        if (x0 != g0) __syncthreads();                          // the previous window has been read
        for (int i = tid; i < K * nw * 8; i += 256) {           // 16-byte piece c of a record = sub-block c >> 1, slots 4 (c & 1) + t
            const int tok = i / (nw * 8), r = i - tok * nw * 8, gi = r >> 3, c = r & 7;
            const uint4 v = ((const uint4*) A)[((size_t) tok * G + x0 + gi) * 8 + c];
            u32* dst = (u32*) (sX + (size_t) gi * MMA_GB + (c >> 2) * 32 + tok * 4) + (c & 3);
            dst[0] = v.x; dst[4] = v.y; dst[8] = v.z; dst[12] = v.w;
        }
        for (int i = tid; i < K * nw; i += 256) {
            const int tok = i / nw, gi = i - tok * nw, t = tok >> 1, v = tok & 1;
            const size_t o = ((size_t) tok * G + x0 + gi) * 4;
            const float4 d = *(const float4*) (d8 + o); const int4 s4 = *(const int4*) (sa + o);
            float* dst = (float*) (sX + (size_t) gi * MMA_GB + 64 + t);
            dst[v * 2] = d.x; dst[v * 2 + 1] = d.y; dst[32 + v * 2] = d.z; dst[32 + v * 2 + 1] = d.w;
            int* dm = (int*) dst + 16;
            dm[v * 2] = F_MAGIC_I - s4.x; dm[v * 2 + 1] = F_MAGIC_I - s4.y; dm[32 + v * 2] = F_MAGIC_I - s4.z; dm[32 + v * 2 + 1] = F_MAGIC_I - s4.w;
        }
        __syncthreads();
        for (int g = x0; g < x0 + nw; ++g) {
            const uint4* X = sX + (size_t) (g - x0) * MMA_GB;
            const u32* Wn = Wc + (size_t) (g + 1) * 7 * CH;
            const bool more = g + 1 < g1;
            u32 lo[RT][4], hi[RT][4], l2[RT][4], c6[RT];
            float dhv[RT];
#pragma unroll
            for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) { lo[j][q] = w[j][q] & 0x00FF00FFu; hi[j][q] = (w[j][q] >> 8) & 0x00FF00FFu; }
            if (more) {                                         // next group's bytes 0..15 (the ones of this group are in lo / hi now)
#pragma unroll
                for (int j = 0; j < RT; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) w[j][q] = Wn[q * CH + 32 * j];
            }
            float fp[RT][2][4];
            uint4 bv; float4 dv; int4 mv;
#pragma unroll
            for (int q = 0; q < 4; ++q) {                       // sub-block q
                if (q == 2) {
#pragma unroll
                    for (int j = 0; j < RT; ++j) {
                        l2[j][0] = w[j][4] & 0x00FF00FFu; l2[j][1] = (w[j][4] >> 8) & 0x00FF00FFu;
                        l2[j][2] = w[j][5] & 0x00FF00FFu; l2[j][3] = (w[j][5] >> 8) & 0x00FF00FFu;
                        c6[j] = (w[j][6] & 0xFFu) | ((w[j][6] & 0xFF00u) << 8);
                        dhv[j] = __half2float(__ushort_as_half((unsigned short) (w[j][6] >> 16)));
                    }
                    if (more) {
#pragma unroll
                        for (int j = 0; j < RT; ++j)
#pragma unroll
                            for (int q2 = 4; q2 < 7; ++q2) w[j][q2] = Wn[q2 * CH + 32 * j];
                    }
                }
                __syncwarp();                                   // the previous sub-block's fragments have been read
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    uint4 v0, v1;
                    if (q < 2) {                                // steps 2q, 2q + 1 of bytes 0..15: record words 8q .. 8q + 7
                        DIGIT_STEP(lo[j][0], hi[j][0], v0.x) DIGIT_STEP(lo[j][1], hi[j][1], v0.y) DIGIT_STEP(lo[j][2], hi[j][2], v0.z) DIGIT_STEP(lo[j][3], hi[j][3], v0.w)
                        DIGIT_STEP(lo[j][0], hi[j][0], v1.x) DIGIT_STEP(lo[j][1], hi[j][1], v1.y) DIGIT_STEP(lo[j][2], hi[j][2], v1.z) DIGIT_STEP(lo[j][3], hi[j][3], v1.w)
                    } else if (q == 2) {                        // step 4 of bytes 0..15 (words 16..19); steps 0, 1 of bytes 16..23 (words 20..23)
                        DIGIT_STEP(lo[j][0], hi[j][0], v0.x) DIGIT_STEP(lo[j][1], hi[j][1], v0.y) DIGIT_STEP(lo[j][2], hi[j][2], v0.z) DIGIT_STEP(lo[j][3], hi[j][3], v0.w)
                        DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y) DIGIT_STEP(l2[j][0], l2[j][1], v1.z) DIGIT_STEP(l2[j][2], l2[j][3], v1.w)
                    } else {                                    // steps 2, 3 (words 24..27), step 4 and bytes 24, 25 (words 28..31)
                        DIGIT_STEP(l2[j][0], l2[j][1], v0.x) DIGIT_STEP(l2[j][2], l2[j][3], v0.y) DIGIT_STEP(l2[j][0], l2[j][1], v0.z) DIGIT_STEP(l2[j][2], l2[j][3], v0.w)
                        DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y)
                        u32 c = c6[j];
                        const u32 t0 = c * 3u; c = t0 & 0x00FF00FFu; const u32 t1 = c * 3u; c = t1 & 0x00FF00FFu; const u32 t2 = c * 3u; c = t2 & 0x00FF00FFu; const u32 t3 = c * 3u;
                        v1.z = __byte_perm(t0, t1, 0x7531); v1.w = __byte_perm(t2, t3, 0x7531);   // elements 120..127 in natural order
                    }
                    stg[j][lane >> 4][0][lane & 15] = v0;
                    stg[j][lane >> 4][1][lane & 15] = v1;
                }
                __syncwarp();
                if ((q & 1) == 0) {                             // B fragments of sub-blocks q, q + 1 (token gq), scales and M - sums (tokens 2 tq, 2 tq + 1)
                    bv = gq < K ? X[(q >> 1) * 32 + gq * 4 + tq] : make_uint4(0u, 0u, 0u, 0u);
                    dv = ((const float4*) X)[64 + (q >> 1) * 8 + tq];
                    mv = ((const int4*) X)[64 + (q >> 1) * 8 + 4 + tq];
                }
                const u32 b0 = (q & 1) ? bv.z : bv.x, b1 = (q & 1) ? bv.w : bv.y;
                const int c0 = (q & 1) ? mv.y : mv.x, c1 = (q & 1) ? mv.w : mv.z;
                const float s0 = (q & 1) ? dv.y : dv.x, s1 = (q & 1) ? dv.w : dv.z;
#pragma unroll
                for (int j = 0; j < RT; ++j)
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        u32 Af[4]; int D[4];
                        ldsm_x4(Af, &stg[j][f][lane >> 4][lane & 15]);
                        mma_s8c(D, Af, b0, b1, c0, c1);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x = __int_as_float(D[p]) - F_MAGIC_F;                // = (float) (isum - ss), exactly
                            if (q == 0) fp[j][f][p] = 0.0f;
                            fp[j][f][p] += ((p & 1) ? s1 : s0) * x;
                        }
                        if (q == 3) {
                            const float dh0 = __shfl_sync(0xFFFFFFFFu, dhv[j], 16 * f + gq), dh1 = __shfl_sync(0xFFFFFFFFu, dhv[j], 16 * f + gq + 8);
#pragma unroll
                            for (int p = 0; p < 4; ++p) acc[j][f][p] += (p < 2 ? dh0 : dh1) * fp[j][f][p];
                        }
                    }
            }
        }
    }
    if (MVM_TRIG) pdl_launch();                                    // the successor may launch while the results are stored
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tok = 2 * tq + (p & 1);
                if (tok < K) Y[((size_t) tok * parts + part) * yrows + wrow + 32 * j + 16 * f + gq + 8 * (p >> 1)] = acc[j][f][p] * ir[p & 1];
            }
}
static bool validate_grid, paired; static unsigned quad_calls; static char arm;
static float* scratch_grid;
static unsigned* mismatch;
static unsigned calls, ref_calls, paired_calls;
__global__ void compare_grid(const unsigned* left,const unsigned* right,size_t n,unsigned* error) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        if(left[i]!=right[i] || (left[i]&0x7f800000u)==0x7f800000u) atomicOr(error,1u);
}
template <int RT, bool GT, int Tiles = 1>
__global__ __launch_bounds__(256, Tiles == 4 ? 1 : 2) void mvm_mma_kernel(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                         const int G, const int parts, const int yrows, const int total, const ssq_t* ssq, const GateArgs ga, const int WG, const int GR) {
    // Only unfused projections use multiple tiles. The gate has a separate
    // launch for batches above eight rows. Each tile keeps the narrow scales.
    static_assert(Tiles == 1 || ((Tiles == 2 || Tiles == 4) && !GT && RT == 1));
    const int start = 8 * Tiles * blockIdx.z;
    const int K = min(8 * Tiles, total - start);
    A += start * G * 128;
    d8 += start * G * 4;
    sa += start * G * 4;
    Y += (size_t) start * parts * yrows;
    if (ssq) ssq += start;
    __shared__ __align__(16) uint4 sD[8][RT][2][2][16];         // [warp][row set][fragment][k half][row]: one sub-block of the warp's rows
    extern __shared__ __align__(16) uint4 sX[];                 // activation window: per group [pair of sub-blocks][token][lane t] B fragments,
                                                                // then [pair][scales, M - sums][lane t] for tokens 2 t, 2 t + 1
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, gq = lane >> 2, tq = lane & 3;
    if (MVM_TRIG == 0) pdl_launch();
    if (GT && (int) blockIdx.y < ga.gy) {
        float* red = (float*) &sD[0][0][0][0][0];               // [token][warp]
        const int r0 = (blockIdx.y * gridDim.x + blockIdx.x) * GR;
        if (r0 >= GATE96) return;
        pdl_wait();
        float ir[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) ir[t] = t < K ? ssq_rms_inv(ssq[t], D_MODEL) : 0.0f;
        for (int row = r0; row < min(r0 + GR, GATE96); ++row) {
            const half* Wg = row < 48 ? ga.wb + (size_t) row * D_MODEL : ga.wa + (size_t) (row - 48) * D_MODEL;
            float acc[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] = 0;
            for (int e = tid; e < D_MODEL; e += 256) {
                const float w = __half2float(Wg[e]), nwe = ga.nw[e];
#pragma unroll
                for (int t = 0; t < 8; ++t) if (t < K) acc[t] += w * (ga.x[(size_t) t * D_MODEL + e] * ir[t] * nwe);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) if (t < K) { const float a = warp_sum(acc[t]); if (lane == 0) red[t * 8 + wp] = a; }
            __syncthreads();
            if (tid < K) { float s = 0; for (int i = 0; i < 8; ++i) s += red[tid * 8 + i]; ga.out[tid * GATE96 + row] = s; }
            __syncthreads();
        }
        if (MVM_TRIG) pdl_launch();
        return;
    }
    const int part = blockIdx.y - (GT ? ga.gy : 0);
    const int g0 = part * G / parts, g1 = (part + 1) * G / parts;        // (32-bit: partitions x groups < 2^15)
    const int rowb = blockIdx.x * 256 * RT, wrow = rowb + wp * 32 * RT;             // rows of this warp: wrow + 32 j + lane
    const u32* Wc = W + (size_t) (rowb / CH) * G * 7 * CH + (wrow % CH) + lane;
    u32 w[RT][7];
    {
        const u32* Wg_ = Wc + (size_t) g0 * 7 * CH;
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int q = 0; q < 7; ++q) w[j][q] = Wg_[q * CH + 32 * j];
    }
    pdl_wait();                                                 // the first weights are requested before the previous kernel is done
    float ir[Tiles][2];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile)
#pragma unroll
        for (int v = 0; v < 2; ++v) ir[tile][v] = (ssq && tile * 8 + 2 * tq + v < K) ? ssq_rms_inv(ssq[tile * 8 + 2 * tq + v], D_MODEL) : 1.0f;
    float acc[Tiles][RT][2][4];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile)
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int p = 0; p < 4; ++p) acc[tile][j][f][p] = 0.0f;
    uint4 (*stg)[2][2][16] = sD[wp];
    for (int x0 = g0; x0 < g1; x0 += WG) {
        const int nw = min(WG, g1 - x0);
        if (x0 != g0) __syncthreads();                          // the previous window has been read
        for (int i = tid; i < K * nw * 8; i += 256) {           // 16-byte piece c of a record = sub-block c >> 1, slots 4 (c & 1) + t
            const int tok = i / (nw * 8), r = i - tok * nw * 8, gi = r >> 3, c = r & 7;
            const uint4 v = ((const uint4*) A)[((size_t) tok * G + x0 + gi) * 8 + c];
            u32* dst = (u32*) (sX + (size_t) (gi * Tiles + tok / 8) * MMA_GB + (c >> 2) * 32 + (tok % 8) * 4) + (c & 3);
            dst[0] = v.x; dst[4] = v.y; dst[8] = v.z; dst[12] = v.w;
        }
        for (int i = tid; i < 8 * Tiles * nw; i += 256) {
            const int tok = i / nw, gi = i - tok * nw, t = tok >> 1, v = tok & 1;
            const size_t o = ((size_t) min(tok, K - 1) * G + x0 + gi) * 4;
            const float4 d = *(const float4*) (d8 + o); const int4 s4 = *(const int4*) (sa + o);
            float* dst = (float*) (sX + (size_t) (gi * Tiles + tok / 8) * MMA_GB + 64 + (t % 4));
            dst[v * 2] = d.x; dst[v * 2 + 1] = d.y; dst[32 + v * 2] = d.z; dst[32 + v * 2 + 1] = d.w;
            int* dm = (int*) dst + 16;
            dm[v * 2] = F_MAGIC_I - s4.x; dm[v * 2 + 1] = F_MAGIC_I - s4.y; dm[32 + v * 2] = F_MAGIC_I - s4.z; dm[32 + v * 2 + 1] = F_MAGIC_I - s4.w;
        }
        __syncthreads();
        for (int g = x0; g < x0 + nw; ++g) {
            const uint4* group = sX + (size_t) (g - x0) * Tiles * MMA_GB;
            const u32* Wn = Wc + (size_t) (g + 1) * 7 * CH;
            const bool more = g + 1 < g1;
            u32 lo[RT][4], hi[RT][4], l2[RT][4], c6[RT];
            float dhv[RT];
            __syncwarp();
#pragma unroll
            for (int j=0;j<RT;++j)
                stg[j][0][lane>>4][lane&15]=make_uint4(w[j][0],w[j][1],w[j][2],w[j][3]);
            __syncwarp();
#pragma unroll
            for (int j=0;j<RT;++j) {
                u32 v[4];
                ldsm_x4(v,&stg[j][0][lane>>4][lane&15]);
#pragma unroll
                for (int r=0;r<4;++r) { lo[j][r]=v[r]&0x00FF00FFu; hi[j][r]=(v[r]>>8)&0x00FF00FFu; }
            }
            if (more) {                                         // next group's bytes 0..15 (the ones of this group are in lo / hi now)
#pragma unroll
                for (int j = 0; j < RT; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) w[j][q] = Wn[q * CH + 32 * j];
            }
            float fp[Tiles][RT][2][4];
            uint4 bv[Tiles]; float4 dv[Tiles]; int4 mv[Tiles];
#pragma unroll
            for (int q = 0; q < 4; ++q) {                       // sub-block q
                if (q == 2) {
#pragma unroll
                    for (int j = 0; j < RT; ++j) {
                        l2[j][0] = w[j][4] & 0x00FF00FFu; l2[j][1] = (w[j][4] >> 8) & 0x00FF00FFu;
                        l2[j][2] = w[j][5] & 0x00FF00FFu; l2[j][3] = (w[j][5] >> 8) & 0x00FF00FFu;
                        c6[j] = (w[j][6] & 0xFFu) | ((w[j][6] & 0xFF00u) << 8);
                        dhv[j] = __half2float(__ushort_as_half((unsigned short) (w[j][6] >> 16)));
                    }
                    if (more) {
#pragma unroll
                        for (int j = 0; j < RT; ++j)
#pragma unroll
                            for (int q2 = 4; q2 < 7; ++q2) w[j][q2] = Wn[q2 * CH + 32 * j];
                    }
                }
                if (q==3) __syncwarp();
                u32 upper[RT][4];
#pragma unroll
                for (int j=0;j<RT;++j) {
                    uint4 v0,v1;
                    if (q==2) {
                        DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y) DIGIT_STEP(l2[j][0], l2[j][1], v1.z) DIGIT_STEP(l2[j][2], l2[j][3], v1.w)
                    } else if (q==3) {                         // steps 2, 3 (words 24..27), step 4 and bytes 24, 25 (words 28..31)
                        DIGIT_STEP(l2[j][0], l2[j][1], v0.x) DIGIT_STEP(l2[j][2], l2[j][3], v0.y) DIGIT_STEP(l2[j][0], l2[j][1], v0.z) DIGIT_STEP(l2[j][2], l2[j][3], v0.w)
                        DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y)
                        u32 c = c6[j];
                        const u32 t0 = c * 3u; c = t0 & 0x00FF00FFu; const u32 t1 = c * 3u; c = t1 & 0x00FF00FFu; const u32 t2 = c * 3u; c = t2 & 0x00FF00FFu; const u32 t3 = c * 3u;
                        v1.z = __byte_perm(t0, t1, 0x7531); v1.w = __byte_perm(t2, t3, 0x7531);   // elements 120..127 in natural order
                    }
                    if (q==2) stg[j][1][lane>>4][lane&15]=v1;
                    if (q==3) {
                        stg[j][lane>>4][0][lane&15]=v0;
                        stg[j][lane>>4][1][lane&15]=v1;
                    }
                }
                if (q>=2) __syncwarp();
                if (q==2) {
#pragma unroll
                    for (int j=0;j<RT;++j)
                        ldsm_x4(upper[j],&stg[j][1][lane>>4][lane&15]);
                }
                if ((q & 1) == 0) {
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const uint4* X = group + tile * MMA_GB;
                        bv[tile] = tile * 8 + gq < K ? X[(q >> 1) * 32 + gq * 4 + tq] : make_uint4(0u, 0u, 0u, 0u);
                        dv[tile] = ((const float4*) X)[64 + (q >> 1) * 8 + tq];
                        mv[tile] = ((const int4*) X)[64 + (q >> 1) * 8 + 4 + tq];
                    }
                }
#pragma unroll
                for (int j = 0; j < RT; ++j)
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        u32 Af[4]; int D[4];
                        if (q==3) ldsm_x4(Af, &stg[j][f][lane>>4][lane&15]);
                        else {
#pragma unroll
                            for(int r=0;r<2;++r) {
                                const int idx=2*f+r;
                                DIGIT_STEP(lo[j][idx],hi[j][idx],Af[r])
                                if(q<2) { DIGIT_STEP(lo[j][idx],hi[j][idx],Af[r+2]) }
                                else Af[r+2]=upper[j][idx];
                            }
                        }
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
                            const u32 b0 = (q & 1) ? bv[tile].z : bv[tile].x, b1 = (q & 1) ? bv[tile].w : bv[tile].y;
                            const int c0 = (q & 1) ? mv[tile].y : mv[tile].x, c1 = (q & 1) ? mv[tile].w : mv[tile].z;
                            const float s0 = (q & 1) ? dv[tile].y : dv[tile].x, s1 = (q & 1) ? dv[tile].w : dv[tile].z;
                            mma_s8c(D, Af, b0, b1, c0, c1);
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const float x = __int_as_float(D[p]) - F_MAGIC_F;                // = (float) (isum - ss), exactly
                                if (q == 0) fp[tile][j][f][p] = 0.0f;
                                fp[tile][j][f][p] += ((p & 1) ? s1 : s0) * x;
                            }
                            if (q == 3) {
                                const float dh0 = __shfl_sync(0xFFFFFFFFu, dhv[j], 16 * f + gq), dh1 = __shfl_sync(0xFFFFFFFFu, dhv[j], 16 * f + gq + 8);
#pragma unroll
                                for (int p = 0; p < 4; ++p) acc[tile][j][f][p] += (p < 2 ? dh0 : dh1) * fp[tile][j][f][p];
                            }
                        }
                    }
            }
        }
    }
    if (MVM_TRIG) pdl_launch();                                    // the successor may launch while the results are stored
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile)
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int tok = tile * 8 + 2 * tq + (p & 1);
                    if (tok < K) Y[((size_t) tok * parts + part) * yrows + wrow + 32 * j + 16 * f + gq + 8 * (p >> 1)] = acc[tile][j][f][p] * ir[tile][p & 1];
                }
}
void instantiate(){
cudaFuncSetAttribute(mvm_mma_kernel<1,false,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<4>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(mvm_mma_kernel<1,false,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<4>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(mvm_mma_kernel<1,false,4>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<4>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
}

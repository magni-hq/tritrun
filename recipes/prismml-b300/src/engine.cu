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
#ifdef TR_QUAD_PREFILL
static const int KMAX = 512;
#elif defined(TR_PAIR_PREFILL)
static const int KMAX = 256;
#else
static const int KMAX = 128;
#endif         // tokens per step (prefill width)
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

template <int GRP, bool Packed = false, bool Partial = false>                                              // GRP: see part_sum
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
            // From shift four onward each warp owns the same 128 elements.
            if (Packed && sh <= 4) __syncwarp();
            else __syncthreads();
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
    if constexpr (Packed) {
        // Write the MMA shared-memory layout directly. Each group holds one
        // or two tiles of 256 activation words followed by 64 metadata words.
        // A partial suffix of up to eight rows occupies one tile after all full pairs.
        const int tiles = Partial ? (gridDim.y - (k & ~15) <= 8 ? 1 : 2) : (gridDim.y == 8 ? 1 : 2);
        const int t = k & 7, c = wd >> 2;
        u32* buf = (u32*) a.A + (((size_t) (k / (8 * tiles)) * a.G + gg) * tiles + (k / 8) % tiles) * 320;
        const int at = ((c >> 2) * 32 + t * 4 + (wd & 3)) * 4 + (c & 3);
        const int live = min(8, int(gridDim.y) - (k & ~7));
        buf[at] = word;
        // Each live row initializes a distinct residue class of unused rows.
        if constexpr (Partial)
            for (int u = t + live; u < 8; u += live) buf[at + 16 * (u - t)] = 0;
        if ((tid & 7) == 0) {
            const int sub = el >> 5;
            const int i = 256 + (sub >> 1) * 32 + (t >> 1) * 4 + (t & 1) * 2 + (sub & 1);
            buf[i] = __float_as_uint(m / 127.0f);
            buf[i + 16] = F_MAGIC_I - sum;
            if constexpr (Partial)
                for (int u = t + live; u < 8; u += live) {
                    buf[i + 2 * (u - t)] = 0;
                    buf[i + 16 + 2 * (u - t)] = F_MAGIC_I;
                }
        }
        return;
    }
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
#include "wide_offset.hpp"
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
    const int first = KMAX > 128 ? blockIdx.z * TOK : 0;
    auto aoff = [&](const int i) -> int { return wide_offset<KMAX, TOK>(i, first); };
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
                    const int tok = first + tok0 + t * 8 + 2 * tig + v;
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
            const int tok = first + tok0 + t * 8 + 2 * tig + v;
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
                                  const int* slots, const int* positions, float* prefix, int width) {
    int i = blockIdx.y;
    const int slot = slots[i];
    if (i && slots[i-1] == slot) return;
    float* state = pool + (size_t)slot * 3 * QKV;
    const int first = i;
    float* input = state;
    for (; i < K && slots[i] == slot; ++i) {
        float* output = state;
        if (prefix && i+1 < K && slots[i+1] == slot)
            output = prefix + (i - first / width) * 3 * QKV;
        convqk_step<1, GRP, false, false>(y + (size_t)i * parts * rows, parts, rows, ck,
            input, output, qkv + i * QKV, nullptr, nullptr, 1,
            zs ? zs + i * (QKV + D_INNER) : nullptr, 0, positions[i] == 0);
        input = output;
    }
}

__global__ void batch_gdn_kernel(const float* qkv, const float* gates, const float* dt,
                                 const float* a, float* pool, float* out, int K,
                                 const int* slots, const int* positions, float* prefix, int width) {
    int i = blockIdx.z;
    const int slot = slots[i];
    if (i && slots[i-1] == slot) return;
    float* state = pool + (size_t)slot * 48 * 128 * 128;
    const int first = i;
    float* input = state;
    for (; i < K && slots[i] == slot; ++i) {
        float* output = state;
        if (prefix && i+1 < K && slots[i+1] == slot)
            output = prefix + (i - first / width) * 48 * 128 * 128;
        gdn_step<1, false, false>(qkv + i * QKV, gates + i * GATE96, dt, a,
            input, output, out + i * D_INNER, 1, 0, positions[i] == 0);
        input = output;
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
__device__ __forceinline__ int prompt_slot(int4 slots, int z) {
    return z < 2 ? (z ? slots.y : slots.x) : (z == 2 ? slots.z : slots.w);
}

template <int TT, bool Group = false>
__global__ __launch_bounds__(128) void convqk_wide_kernel(const float* yA, int parts, int yrows, const float* ck, const float* st_in, float* st_out, float* qkv, int K,
                                                      int4 slots = {}, bool reset = false) {
    if constexpr (Group) {
        const size_t row = (size_t) blockIdx.z * K;
        const size_t offset = (size_t) prompt_slot(slots, blockIdx.z) * 3 * QKV;
        yA += row * parts * yrows;
        qkv += row * QKV;
        st_in += offset;
        st_out += offset;
    }
    __shared__ float ps[TT][4];
    const int b = blockIdx.x, k0 = blockIdx.y * TT, tid = threadIdx.x, ch = b * 128 + tid;
    float x[TT + 3];                                            // inputs of tokens k0 - 3 .. k0 + TT - 1
#pragma unroll
    for (int j = 0; j < TT + 3; ++j) {
        const int kk = k0 - 3 + j;
        x[j] = kk < 0 ? (Group && reset ? 0.f : st_in[3 * ch + 3 + kk]) : (kk < K ? part_sum(yA + (size_t) kk * parts * yrows + ch, parts, yrows) : 0.0f);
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
template <int TT, int NTH, bool Pair = false>
__global__ __launch_bounds__(NTH) void gdn_wide_kernel(const float* qkv, const float* g_raw, const float* dt_bias, const float* ssm_a,
                                                       const float* S_in, float* S_out, float* out, int K, int4 slots = {}, bool reset = false) {
    if constexpr (Pair) {
        int row = blockIdx.z * K;
        int slot = prompt_slot(slots, blockIdx.z);
        size_t off = (size_t) slot * 48 * 128 * 128;
        qkv += row * QKV;
        g_raw += row * GATE96;
        out += row * D_INNER;
        S_in += off;
        S_out += off;
    }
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
        for (int i = 0; i < NR / 4; ++i) { const float4 v = Pair && reset ? float4{} : *(const float4*) (Sr + 4 * L * i + 4 * sub); s_[cc][4 * i] = v.x; s_[cc][4 * i + 1] = v.y; s_[cc][4 * i + 2] = v.z; s_[cc][4 * i + 3] = v.w; }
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

template <int GRP = 1, bool Batch = false, bool Pair = false>
__global__ void attn_prep_kernel(const float* yA, int parts, int yrows, const float* qn, const float* kn,
                                 float* Q, float* gate, half* kc, half* vc, int ctx, int pos, float theta_base, int hb0, std::conditional_t<Pair, int2, AttentionPos<Batch>> posd = {}, int nc = 1 << 30,
                                 int kv8 = 0) {
    pdl_launch();
    pdl_wait();
    if constexpr (Pair) {
        const bool second = blockIdx.y >= 128;
        const size_t off = (size_t) (second ? posd.y : posd.x) * 4 * ctx * (kv8 ? 136 : 256);
        kc += off;
        vc += off;
        if (second) pos -= 128;
    } else if constexpr (Batch) {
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

// Pinned Bonsai GGUF. Suppress end-of-generation logits before both
// greedy selection and sampling. Each bit describes a row, not a slot.
__global__ void mask_bonsai_eog(float* logits, int stride, unsigned mask) {
    const int row = threadIdx.x / 5;
    const int col = threadIdx.x % 5;
    if (mask & (1u << row)) {
        const int id = col == 0 ? 248044 : col == 1 ? 248046 : 248063 + col - 2;
        logits[row * stride + id] = __int_as_float(0xff800000);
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
template <int HPB, bool KV8 = false, bool Pair = false>
__global__ __launch_bounds__(HPB * 32) void attn_wide2_kernel(const float* Q, const float* gate, const half* kc, const half* vc, int ctx, int pos, float* out, int K,
                                                             int SPW, float* part, float2* pml, int2 ids = {}) {
    if constexpr (Pair) {
        // Keep global row numbers for Q and partials, local positions for KV and the mask.
        const bool second = blockIdx.y >= 8;
        const size_t off = (size_t) (second ? ids.y : ids.x) * 4 * ctx * (KV8 ? 136 : 256);
        kc += off;
        vc += off;
        if (second) pos -= 128;
    }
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
__global__ __launch_bounds__(256) void attn_wide_combine(const float* part, const float2* pml, const float* gate, float* out, int pos, int K, int SPW, int S, bool pair = false) {
    if (pair && blockIdx.y >= 128) pos -= 128;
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
template <int RT, bool GT, int Tiles = 1, bool Fixed = false, bool Pad = false, bool Packed = false, int Shape = 0, bool Partial = false>
__global__ __launch_bounds__(256, 2) void mvm_mma_kernel(const u32* W, const signed char* A, const float* d8, const int* sa, float* Y,
                                                         const int in_G, const int in_parts, const int in_yrows, const int total, const ssq_t* ssq, const GateArgs ga, const int in_WG, const int GR) {
    // A full feed-forward window covers ten groups per partition.
    static_assert(!Fixed || (!Pad && RT == 1 && !GT));
    static_assert(!Pad || Tiles == 2);
    // Packed input, gate, output and down projections retain their original
    // partition boundaries, including uneven down partitions.
    // Shape 5 uses the fixed feed-forward partition with transposed fragments.
    constexpr bool Shaped = Shape != 0 && Shape != 5;
    static_assert(Shape != 5 || (Fixed && Packed));
    static_assert(!Shaped || (Packed && !Fixed && !Pad && RT == 1 && Shape >= 1 && Shape <= 4));
    const int G = Fixed ? 40 : !Shaped ? in_G : Shape == 4 ? 136 : Shape == 3 ? 48 : 40;
    const int parts = Fixed ? 4 : !Shaped ? in_parts : Shape >= 3 ? 24 : 8;
    const int yrows = Fixed ? 34816 : !Shaped ? in_yrows : Shape >= 3 ? 5120 : Shape == 2 ? 16384 : 14336;
    const int WG = Fixed ? 10 : !Shaped ? in_WG : (G + parts - 1) / parts;
    if constexpr (Shape == 3 || Shape == 4) ssq = nullptr;
    // Only unfused projections use multiple tiles. The gate has a separate
    // launch for batches above eight rows. Each tile keeps the narrow scales.
    static_assert(Tiles == 1 || (Tiles == 2 && !GT && RT == 1));
    const int start = 8 * Tiles * blockIdx.z;
    static_assert(!Partial || (Packed && Shape != 0 && Tiles == 2));
    const int K = !Partial && (Fixed || Shaped) ? 8 * Tiles : min(8 * Tiles, total - start);
    A += start * G * (Packed ? 160 : 128);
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
    // A nested unrolled loop changes the narrow scale loads on Blackwell.
    constexpr bool Transpose = (Shaped && Tiles == 1) || Shape == 5;
    // Defer the inverse on specialized packed projections to keep it out of the fragment loop.
    float early[Tiles][2];
    if constexpr (Shape == 0) {
        if constexpr (Tiles == 1) {
#pragma unroll
            for (int v = 0; v < 2; ++v) early[0][v] = (ssq && 2 * tq + v < K) ? ssq_rms_inv(ssq[2 * tq + v], D_MODEL) : 1.0f;
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile)
#pragma unroll
                for (int v = 0; v < 2; ++v) early[tile][v] = (ssq && tile * 8 + 2 * tq + v < K) ? ssq_rms_inv(ssq[tile * 8 + 2 * tq + v], D_MODEL) : 1.0f;
        }
    }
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
    // The single-tile down projection fits all five or six groups at once.
    constexpr bool SingleWindow = Shape == 4 && Tiles == 1;
    for (int x0 = g0; SingleWindow || x0 < g1; x0 += WG) {
        const int nw = SingleWindow ? g1 - g0 : min(WG, g1 - x0);
        if (x0 != g0) __syncthreads();                          // the previous window has been read
        if constexpr (Packed) {
            for (int i = tid; i < Tiles * nw * MMA_GB; i += 256)
#if __CUDA_ARCH__ >= 800
                cp_async16(sX + i, ((const uint4*) A) + (size_t) x0 * Tiles * MMA_GB + i);
#else
                sX[i] = ((const uint4*) A)[(size_t) x0 * Tiles * MMA_GB + i];
#endif
            cp_async_commit();
            cp_async_wait<0>();
        } else {
            // Keep the one-tile address arithmetic identical to the narrow kernel.
            for (int i = tid; i < K * nw * 8; i += 256) {           // 16-byte piece c of a record = sub-block c >> 1, slots 4 (c & 1) + t
                const int tok = i / (nw * 8), r = i - tok * nw * 8, gi = r >> 3, c = r & 7;
                const uint4 v = ((const uint4*) A)[((size_t) tok * G + x0 + gi) * 8 + c];
                u32* dst = (u32*) (sX + (size_t) (Tiles == 1 ? gi : gi * Tiles + tok / 8) * MMA_GB + (c >> 2) * 32 + (Tiles == 1 ? tok : tok % 8) * 4) + (c & 3);
                dst[0] = v.x; dst[4] = v.y; dst[8] = v.z; dst[12] = v.w;
            }
            // Fill the final scale pair even when only the first row is live.
            for (int i = tid; i < (Pad ? 8 * Tiles : K) * nw; i += 256) {
                const int tok = i / nw, gi = i - tok * nw, t = tok >> 1, v = tok & 1;
                const size_t o = ((size_t) (Pad ? min(tok, K - 1) : tok) * G + x0 + gi) * 4;
                const float4 d = *(const float4*) (d8 + o); const int4 s4 = *(const int4*) (sa + o);
                float* dst = (float*) (sX + (size_t) (Tiles == 1 ? gi : gi * Tiles + tok / 8) * MMA_GB + 64 + (Tiles == 1 ? t : t % 4));
                dst[v * 2] = d.x; dst[v * 2 + 1] = d.y; dst[32 + v * 2] = d.z; dst[32 + v * 2 + 1] = d.w;
                int* dm = (int*) dst + 16;
                dm[v * 2] = F_MAGIC_I - s4.x; dm[v * 2 + 1] = F_MAGIC_I - s4.y; dm[32 + v * 2] = F_MAGIC_I - s4.z; dm[32 + v * 2 + 1] = F_MAGIC_I - s4.w;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int g = x0; g < x0 + nw; ++g) {
            const uint4* group = sX + (size_t) (g - x0) * Tiles * MMA_GB;
            const u32* Wn = Wc + (size_t) (g + 1) * 7 * CH;
            const bool more = g + 1 < g1;
            u32 lo[RT][4], hi[RT][4], l2[RT][4], c6[RT];
            float dhv[RT];
            if constexpr (Transpose) {
                // Exchange bytes 0..15 once before decoding five planes in fragment order.
                __syncwarp();
#pragma unroll
                for (int j = 0; j < RT; ++j)
                    stg[j][0][lane >> 4][lane & 15] = make_uint4(w[j][0], w[j][1], w[j][2], w[j][3]);
                __syncwarp();
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    u32 v[4];
                    ldsm_x4(v, &stg[j][0][lane >> 4][lane & 15]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) { lo[j][r] = v[r] & 0x00FF00FFu; hi[j][r] = (v[r] >> 8) & 0x00FF00FFu; }
                }
            } else {
#pragma unroll
                for (int j = 0; j < RT; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) { lo[j][q] = w[j][q] & 0x00FF00FFu; hi[j][q] = (w[j][q] >> 8) & 0x00FF00FFu; }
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
                u32 upper[RT][4];
                if constexpr (Transpose) {
                    // q=2 uses the untouched half of staging. q=3 reuses both halves.
                    if (q == 3) __syncwarp();
#pragma unroll
                    for (int j = 0; j < RT; ++j) {
                        uint4 v0, v1;
                        if (q == 2) {
                            DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y) DIGIT_STEP(l2[j][0], l2[j][1], v1.z) DIGIT_STEP(l2[j][2], l2[j][3], v1.w)
                        } else if (q == 3) {                         // steps 2, 3 (words 24..27), step 4 and bytes 24, 25 (words 28..31)
                            DIGIT_STEP(l2[j][0], l2[j][1], v0.x) DIGIT_STEP(l2[j][2], l2[j][3], v0.y) DIGIT_STEP(l2[j][0], l2[j][1], v0.z) DIGIT_STEP(l2[j][2], l2[j][3], v0.w)
                            DIGIT_STEP(l2[j][0], l2[j][1], v1.x) DIGIT_STEP(l2[j][2], l2[j][3], v1.y)
                            u32 c = c6[j];
                            const u32 t0 = c * 3u; c = t0 & 0x00FF00FFu; const u32 t1 = c * 3u; c = t1 & 0x00FF00FFu; const u32 t2 = c * 3u; c = t2 & 0x00FF00FFu; const u32 t3 = c * 3u;
                            v1.z = __byte_perm(t0, t1, 0x7531); v1.w = __byte_perm(t2, t3, 0x7531);   // elements 120..127 in natural order
                        }
                        if (q == 2) stg[j][1][lane >> 4][lane & 15] = v1;
                        if (q == 3) {
                            stg[j][lane >> 4][0][lane & 15] = v0;
                            stg[j][lane >> 4][1][lane & 15] = v1;
                        }
                    }
                    if (q >= 2) __syncwarp();
                    if (q == 2) {
#pragma unroll
                        for (int j = 0; j < RT; ++j)
                            ldsm_x4(upper[j], &stg[j][1][lane >> 4][lane & 15]);
                    }
                } else {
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
                        if constexpr (Transpose) {
                            if (q == 3) ldsm_x4(Af, &stg[j][f][lane >> 4][lane & 15]);
                            else {
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    const int idx = 2 * f + r;
                                    DIGIT_STEP(lo[j][idx], hi[j][idx], Af[r])
                                    if (q < 2) { DIGIT_STEP(lo[j][idx], hi[j][idx], Af[r + 2]) }
                                    else Af[r + 2] = upper[j][idx];
                                }
                            }
                        } else {
                            ldsm_x4(Af, &stg[j][f][lane >> 4][lane & 15]);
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
        if constexpr (SingleWindow) break;
    }
    float late[Tiles][2];
    if constexpr (Shape != 0) {
        if constexpr (Tiles == 1) {
#pragma unroll
            for (int v = 0; v < 2; ++v) late[0][v] = (ssq && 2 * tq + v < K) ? ssq_rms_inv(ssq[2 * tq + v], D_MODEL) : 1.0f;
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile)
#pragma unroll
                for (int v = 0; v < 2; ++v) late[tile][v] = (ssq && tile * 8 + 2 * tq + v < K) ? ssq_rms_inv(ssq[tile * 8 + 2 * tq + v], D_MODEL) : 1.0f;
        }
    }
    const auto& inverse = Shape != 0 ? late : early;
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
                    if (tok < K) Y[((size_t) tok * parts + part) * yrows + wrow + 32 * j + 16 * f + gq + 8 * (p >> 1)] = acc[tile][j][f][p] * inverse[tile][p & 1];
                }
}

// ---------------------------------------------------------------------------------------------
// MTP drafts on the GPU: the draft head is the first rows of the LM head (frequent tokens), evaluated in column partitions; the argmax
// of the summed partials picks the draft, whose id and PTQ1_0 embedding row are written for the next draft row and the verification
// step, so a whole round of drafts runs without the host.  Drafts need no bit-identity: verification decides what is kept.
// ---------------------------------------------------------------------------------------------
__global__ void argmax_parts_kernel(const float* y, int parts, int yrows, int n, ssq_t* out) {
    float bv = -1e38f; int bi = 0x7fffffff;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float v = 0;
        for (int p = 0; p < parts; ++p) v += y[(size_t) p * yrows + i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xFFFFFFFFu, bv, o); const int i2 = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    if ((threadIdx.x & 31) == 0) {
        const u32 b = (u32) __float_as_int(bv);
        const u32 ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        atomicMax(out, ((ssq_t) ord << 32) | (ssq_t) (u32) (~(u32) bi));
    }
}
// draft trees: the runner-up of a draft row (the best id other than the top-1 in key[0]) into key[1]
__global__ void argmax2_parts_kernel(const float* y, int parts, int yrows, int n, ssq_t* key) {
    const int ex = (int) (u32) ~(u32) (key[0] & 0xFFFFFFFFu);
    float bv = -1e38f; int bi = 0x7fffffff;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        if (i == ex) continue;
        float v = 0;
        for (int p = 0; p < parts; ++p) v += y[(size_t) p * yrows + i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xFFFFFFFFu, bv, o); const int i2 = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    if ((threadIdx.x & 31) == 0 && bi != 0x7fffffff) {
        const u32 b = (u32) __float_as_int(bv);
        const u32 ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        atomicMax(key + 1, ((ssq_t) ord << 32) | (ssq_t) (u32) (~(u32) bi));
    }
}
// draft trees: an accepted leaf (row src) moves to the row of its depth (dst) before the rollback replay: its recorded conv inputs and
// gates (recurrent layers), its key and value (attention layers, slots pos + src -> pos + dst), its token row and its hidden state
struct TreeGather { float* rec[64]; float* g[64]; half* kc[64]; half* vc[64]; };
__global__ void tree_gather_kernel(const TreeGather t, int ctx, int pos, int src, int dst, uint4* tok_rows, float* hlast, int kv8) {
    const int l = blockIdx.x, tid = threadIdx.x;
    if (l < 64 && t.rec[l]) {
        for (int i = tid; i < QKV; i += blockDim.x) t.rec[l][(size_t) dst * QKV + i] = t.rec[l][(size_t) src * QKV + i];
        if (tid < GATE96) t.g[l][dst * GATE96 + tid] = t.g[l][src * GATE96 + tid];
    } else if (l < 64 && kv8) {                                 // 8-bit cache: int8 rows [4][ctx][256], then FP16 scales [4][ctx][8]
        signed char* kq = (signed char*) t.kc[l]; signed char* vq = (signed char*) t.vc[l];
        for (int i = tid; i < 4 * 256; i += blockDim.x) {
            const size_t a = ((size_t) (i >> 8) * ctx) * 256 + (i & 255);
            kq[a + (size_t) (pos + dst) * 256] = kq[a + (size_t) (pos + src) * 256];
            vq[a + (size_t) (pos + dst) * 256] = vq[a + (size_t) (pos + src) * 256];
        }
        if (tid < 4 * 8) {
            half* ks = (half*) (kq + (size_t) 4 * ctx * 256); half* vs = (half*) (vq + (size_t) 4 * ctx * 256);
            const size_t a = ((size_t) (tid >> 3) * ctx) * 8 + (tid & 7);
            ks[a + (size_t) (pos + dst) * 8] = ks[a + (size_t) (pos + src) * 8];
            vs[a + (size_t) (pos + dst) * 8] = vs[a + (size_t) (pos + src) * 8];
        }
    } else if (l < 64) {
        for (int i = tid; i < 4 * 256; i += blockDim.x) {
            const size_t a = ((size_t) (i >> 8) * ctx) * 256 + (i & 255);
            t.kc[l][a + (size_t) (pos + dst) * 256] = t.kc[l][a + (size_t) (pos + src) * 256];
            t.vc[l][a + (size_t) (pos + dst) * 256] = t.vc[l][a + (size_t) (pos + src) * 256];
        }
    } else if (l == 64) {
        if (tid < 70) tok_rows[(size_t) dst * 70 + tid] = tok_rows[(size_t) src * 70 + tid];
    } else {
        for (int i = tid; i < D_MODEL; i += blockDim.x) hlast[(size_t) dst * D_MODEL + i] = hlast[(size_t) src * D_MODEL + i];
    }
}
// TR_SPEC_RANK (measurement only): the summed draft logits of draft row d, kept for the host to rank the verified token
__global__ void sum_parts_kernel(const float* y, int parts, int yrows, int n, float* out) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float v = 0;
        for (int p = 0; p < parts; ++p) v += y[(size_t) p * yrows + i];
        out[i] = v;
    }
}
// draft d: id -> d_tok[d + 1], embedding row (1120 bytes = 70 x 16) -> rows[d + 1]; the key is cleared for the next draft
// (a cleared key means the pick was done already: profiling repeats launches).  Rows of ids below ndev come from the device table,
// the rarer ones from the mapped host table (one PCIe read of 1120 bytes)
__global__ void draft_pick_kernel(ssq_t* key, const uint4* table, const uint4* htable, int ndev, uint4* rows, int* d_tok, int d, int nv) {
    __shared__ int tok;
    if (threadIdx.x == 0) {
        const ssq_t k = key[0];
        int t = k ? (int) (u32) ~(u32) (k & 0xFFFFFFFFu) : -1;
        if (k && (unsigned) t >= (unsigned) nv) t = 0;
        tok = t;
        if (t >= 0) d_tok[d + 1] = t;
    }
    __syncthreads();
    if (tok < 0) return;
    if (threadIdx.x < 70) rows[(size_t) (d + 1) * 70 + threadIdx.x] = tok < ndev ? table[(size_t) tok * 70 + threadIdx.x] : htable[(size_t) (tok - ndev) * 70 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) key[0] = 0;
}

// ---------------------------------------------------------------------------------------------
// host engine
// ---------------------------------------------------------------------------------------------
// kernel launch, with programmatic dependent launch if pdl (only for kernels that call pdl_wait before touching data of the step)
static bool g_pdl = false;                               // sm_90+ and TR_NOPDL unset; decided at load
template <typename... P, typename... A>
static void klaunch(bool pdl, void (*kern)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A... args) {
    if (!(pdl && g_pdl)) { kern<<<grid, block, smem, s>>>(args...); return; }
    cudaLaunchConfig_t c = {}; c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = s;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, kern, args...));
}

// a launch X(G) with the run length G = g of part_sum (1, 2, 4, 8) as a template argument
#define GRP_SW(g, X) { switch (g) { case 8: X(8); break; case 4: X(4); break; case 2: X(2); break; default: X(1); } }

// occupancy (blocks per SM) of a narrow matmul configuration; its rows per block and groups requested before waiting
template <int K, int NT, int RPT, int PFD> static int mvm_occ() {
    int r = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, mvm_vec_kernel<K, NT, RPT, PFD, MVM_LP, false, 1>, NT, MVM_SMEM(K, 40, 5))); return r;
}
template <int K, int NT, int RPT, int PFD, int MB> static int mvm_occ_mb() {
    int r = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, mvm_vec_kernel_mb<K, NT, RPT, PFD, MVM_LP, false, MB, 1>, NT, MVM_SMEM(K, 40, 5))); return r;
}
template <int NT, int RPT, int PFD> static constexpr int mvm_rpb() { return NT * RPT; }
template <int NT, int RPT, int PFD> static constexpr int mvm_pf() { return PFD; }
template <int NT, int RPT, int PFD> static constexpr int mvm_ntt() { return NT; }

struct Mvm { u32* w = nullptr; int rows = 0, cols = 0, chunks = 0, parts = 1, fold = 1, kfold = 0, yrows = 0; size_t bytes = 0; };   // fold: see mvm_vec_body

// device allocator: one exactly-sized arena for the weights and 8 MB slabs for the rest, because many separate
// cudaMalloc calls waste up to 2 MB each
// device bytes by the tag current at allocation (g_memtag), reported by tr_mem_report (bench/vram.py)
static const char* g_memtag = "misc";
static std::map<std::string, size_t> g_memby;
struct MemTag { const char* old; explicit MemTag(const char* t) : old(g_memtag) { g_memtag = t; } ~MemTag() { g_memtag = old; } };
struct Pool {
    char* base = nullptr; size_t cap = 0, used = 0, total = 0;
    static cudaError_t raw(void** p, size_t n) { g_memby[std::string("raw:") + g_memtag] += n; return (cudaMalloc)(p, n); }
    void arena(size_t n) { CK(raw((void**) &base, n)); cap = n; used = 0; total = n; }
    void* take(size_t n) {
        n = (n + 255) & ~(size_t) 255;
        if (used + n > cap) {
            if (n > (size_t) (6u << 20)) { char* q; CK(raw((void**) &q, n)); total += n; g_memby[g_memtag] += n; return q; }
            const size_t c = (size_t) 8 << 20; { MemTag t_("slab"); CK(raw((void**) &base, c)); } cap = c; used = 0; total += c;
        }
        char* q = base + used; used += n; g_memby[g_memtag] += n; return q;
    }
};
static Pool g_pool;                                      // misc arrays
static Pool g_wpool;                                     // weights
static cudaError_t pool_malloc(void** p, size_t n) { *p = g_pool.take(n); return cudaSuccess; }
#define cudaMalloc(p, n) pool_malloc((void**) (p), (n))

// KV caches that grow with the context actually used: the virtual range of a whole buffer is reserved at load and physical memory is
// mapped in granules (2 MB) as positions are reached, so the pointers (and the CUDA graphs that hold them) never change.  A buffer is
// a set of segments, each a run of positions with a fixed number of bytes per position: FP16 = 4 heads x 512 bytes; 8-bit (TR_KV8) =
// 4 heads x 256 int8 bytes, then 4 heads x 16 scale bytes (layout at attn_prep_kernel).  Growth maps every granule that positions
// 0 .. n - 1 of any segment touch (steps of 4096 positions).  Needs ctx to be a multiple of 4096 above 4096 (a single granule per
// FP16 head gains nothing); otherwise, on Windows, or with TR_KV_FULL=1, the buffers are allocated whole.  The driver API is reached
// through dlopen.
struct KvVm {
#ifndef _WIN32
    typedef CUresult (*fCreate)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    typedef CUresult (*fReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    typedef CUresult (*fMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    typedef CUresult (*fAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    typedef CUresult (*fGran)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    typedef CUresult (*fRelease)(CUmemGenericAllocationHandle);
    fCreate create = nullptr; fReserve reserve = nullptr; fMap map = nullptr; fAccess access = nullptr; fGran gran_q = nullptr; fRelease release = nullptr;
    CUmemAllocationProp prop{};
#endif
    static const int STEP = 4096;                    // positions per growth step
    bool on = false; size_t gran = 0, total = 0; int dev = 0, ctx = 0;
    struct Seg { size_t off, bpp; }; std::vector<Seg> segs;
    std::vector<char*> bufs; std::vector<char> gmap; // reserved buffers; granules mapped (the same in every buffer)
    size_t mapped_pos = 0;                           // positions usable in every segment
    bool init(int ctx_, size_t bytes, bool kv8) {
#ifdef _WIN32
        (void) ctx_; (void) bytes; (void) kv8; return false;
#else
        ctx = ctx_;
        if (getenv("TR_KV_FULL") || ctx % STEP || ctx <= STEP) return false;
        void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD); if (!h) h = dlopen("libcuda.so.1", RTLD_NOW); if (!h) return false;
        create = (fCreate) dlsym(h, "cuMemCreate"); reserve = (fReserve) dlsym(h, "cuMemAddressReserve"); map = (fMap) dlsym(h, "cuMemMap");
        access = (fAccess) dlsym(h, "cuMemSetAccess"); gran_q = (fGran) dlsym(h, "cuMemGetAllocationGranularity"); release = (fRelease) dlsym(h, "cuMemRelease");
        if (!create || !reserve || !map || !access || !gran_q || !release) return false;
        CK(cudaGetDevice(&dev));
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = dev;
        if (gran_q(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !gran) return false;
        if ((size_t) STEP * 512 % gran) return false;  // (a granule above 2 MB: whole buffers)
        total = (bytes + gran - 1) / gran * gran;
        for (int hd = 0; hd < 4; ++hd) {
            if (kv8) { segs.push_back({ (size_t) hd * ctx * 256, 256 }); segs.push_back({ (size_t) 4 * ctx * 256 + (size_t) hd * ctx * 16, 16 }); }
            else segs.push_back({ (size_t) hd * ctx * 512, 512 });
        }
        gmap.assign(total / gran, 0);
        on = true;
        return on;
#endif
    }
    half* alloc() {                                   // one buffer
#ifndef _WIN32
        CUdeviceptr va = 0;
        if (reserve(&va, total, gran, 0, 0) != CUDA_SUCCESS) { fprintf(stderr, "KV: cuMemAddressReserve failed\n"); abort(); }
        bufs.push_back((char*) va); return (half*) va;
#else
        return nullptr;
#endif
    }
    // map every buffer up to n positions per segment (whole growth steps, whole granules), zeroing the new part
    void ensure(size_t n, cudaStream_t st) {
#ifndef _WIN32
        if (!on) return;
        const size_t want = std::min((size_t) ctx, (n + STEP - 1) / STEP * STEP);
        if (want <= mapped_pos) return;
        std::vector<char> need(gmap.size(), 0);
        for (const Seg& sg : segs) { const size_t g0 = sg.off / gran, g1 = std::min(gmap.size(), (sg.off + want * sg.bpp + gran - 1) / gran); for (size_t g = g0; g < g1; ++g) need[g] = 1; }
        CUmemAccessDesc ad{}; ad.location = prop.location; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t added = 0;
        for (size_t g = 0; g < gmap.size();) {
            if (!need[g] || gmap[g]) { ++g; continue; }
            size_t e = g; while (e < gmap.size() && need[e] && !gmap[e]) ++e;          // a run of granules to map
            const size_t len = (e - g) * gran;
            for (char* b : bufs) {
                const CUdeviceptr at = (CUdeviceptr) (b + g * gran);
                CUmemGenericAllocationHandle hdl;
                if (create(&hdl, len, &prop, 0) != CUDA_SUCCESS) { fprintf(stderr, "KV: out of device memory growing the cache to %zu positions\n", want); abort(); }
                if (map(at, len, 0, hdl, 0) != CUDA_SUCCESS || access(at, len, &ad, 1) != CUDA_SUCCESS) { fprintf(stderr, "KV: cuMemMap failed\n"); abort(); }
                release(hdl);                         // the mapping keeps the memory
                CK(cudaMemsetAsync((void*) at, 0, len, st));
            }
            for (size_t k = g; k < e; ++k) gmap[k] = 1;
            added += len; g = e;
        }
        g_memby[std::string("vmm:kv")] += added * bufs.size();
        mapped_pos = want;
#else
        (void) n; (void) st;
#endif
    }
};

struct Layer {
    Mvm A, B, C, D;
    float* attn_norm = nullptr; float* post_norm = nullptr;
    float* qnorm = nullptr; float* knorm = nullptr;                       // attention layers
    float* ssm_norm = nullptr; float* dt_bias = nullptr; float* ssm_a = nullptr; float* conv_k = nullptr;
    half* wb = nullptr; half* wa = nullptr;
    float* conv[2] = {nullptr, nullptr}; float* gdn[2] = {nullptr, nullptr};   // recurrent state: two copies (checkpoint / new)
    float* rec_conv = nullptr; float* g_raw = nullptr;                          // recorded channel inputs [KMAX][10240], gates [KMAX][96]
    half* kc = nullptr; half* vc = nullptr;
    bool recr = false;
};

// plain Q4_0 matrix, stored planar for coalesced row access
struct Q4 { u32* nib = nullptr; half* sc = nullptr; int rows = 0, nblk = 0, cols = 0; };

struct Mtp {
    Q4 eh, qkv, wo, gu, down;                                                   // qkv and gate + up are stacked
    float* enorm = nullptr; float* hnorm = nullptr; float* attn_norm = nullptr; float* post_norm = nullptr; float* head_norm = nullptr;
    float* qnorm = nullptr; float* knorm = nullptr;
    half* kc = nullptr; half* vc = nullptr;
    float* b_e = nullptr; float* b_en = nullptr; float* b_cat = nullptr; float* y0 = nullptr; float* yn = nullptr; float* yq = nullptr;
    float* y1 = nullptr; float* pn = nullptr; float* fg = nullptr; float* fu = nullptr; float* fs = nullptr; float* y2 = nullptr; float* h_next = nullptr;
    float* Q = nullptr; float* gateb = nullptr; float* attn_out = nullptr; float* wo_out = nullptr; ssq_t* slots = nullptr;   // slots[16]
    float* y_logits = nullptr;
    bool ok = false;
};

static bool g_prof = getenv("TR_PROF") != nullptr;
// narrow steps of TR_MMA..8 tokens use the tensor-core kernel (TR_MMA=0: the dp4a kernels only).  Default chosen at load from whole-step
// times against matvec's vector-load dp4a kernel (see load()).  TR_MMA_RT: rows per thread
static int g_mma_min = getenv("TR_MMA") ? atoi(getenv("TR_MMA")) : -1;                // -1: chosen by the engine for the device
static const int g_mma_rt = getenv("TR_MMA_RT") ? atoi(getenv("TR_MMA_RT")) : 1;
static bool mma_ok(int K) { return g_mma_min > 0 && K >= g_mma_min && K <= 8; }
static const int g_rep = getenv("TR_REP") ? std::max(1, atoi(getenv("TR_REP"))) : 1;   // profiling: launches per sample, so that sync latency averages out
static std::map<std::string, std::pair<double, int>> g_times;
#define PROF_BEGIN(st) std::chrono::steady_clock::time_point _t0; if (g_prof) { CK(cudaStreamSynchronize(st)); _t0 = std::chrono::steady_clock::now(); }
#define PROF_END(st, name) if (g_prof) { CK(cudaStreamSynchronize(st)); auto& _r = g_times[name]; _r.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - _t0).count() / g_rep; _r.second++; }

static half* upload_half(const std::vector<float>& v) {
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    half* d; CK(cudaMalloc(&d, v.size() * sizeof(half))); CK(cudaMemcpy(d, h.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice)); return d;
}
static float* upload_f32(const void* src, size_t n) {
    float* d; CK(cudaMalloc(&d, n * sizeof(float))); CK(cudaMemcpy(d, src, n * sizeof(float), cudaMemcpyHostToDevice)); return d;
}
static std::vector<float> to_f32(const gguf::Tensor& t) {
    size_t n = 1; for (auto d : t.ne) n *= d;
    std::vector<float> v(n);
    if (t.type == gguf::T_F32) memcpy(v.data(), t.data, n * 4);
    else if (t.type == gguf::T_F16) for (size_t i = 0; i < n; ++i) { uint16_t h; memcpy(&h, t.data + 2 * i, 2); uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, o; if (e == 0) { o = s; if (m) { float f = std::ldexp((float) m, -24); memcpy(&o, &f, 4); o |= s; } } else if (e == 31) o = s | 0x7f800000 | (m << 13); else o = s | ((e + 112) << 23) | (m << 13); memcpy(&v[i], &o, 4); }
    else throw std::runtime_error("unsupported float tensor type " + t.name);
    return v;
}

struct Engine {
    gguf::File f;
    int ctx = 4096, n_vocab = 248320, n_sm = 40, cc = 75, wide_cap = 1 << 30, mma_wg = 8;
    std::vector<Layer> L;
    Mvm out;                                         // lm head
    Mtp mtp;
    float* out_norm = nullptr; float* signs[3] = {nullptr, nullptr, nullptr};   // 5120, 6144, 17408
    std::vector<float> sign_host[3];
    float* rx = nullptr; float* irms = nullptr; signed char* A = nullptr; float* d8 = nullptr; int* sa = nullptr;
    float* zsum = nullptr;                           // narrow steps: z-gate rows of the DeltaNet input matmul, summed [8][QKV + D_INNER]
    float* ybuf = nullptr; float* y_logits = nullptr; float* qkv = nullptr; float* gout = nullptr; float* gated = nullptr; float* Q = nullptr; float* gate = nullptr; float* attn_out = nullptr;
    float* hlast = nullptr;                          // [KMAX][5120] final-normed hidden of the last step (MTP input)
    ssq_t* am = nullptr; ssq_t* am_host = nullptr;    // argmax keys
    float* emb_host = nullptr; float* logits_host = nullptr;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr; cudaEvent_t ev_main = nullptr, ev_side = nullptr;   // side branch of narrow steps: L2 prefetch of the next matrix
    int pf_on = 1, mvm_res[5] = { 0, 0, 0, 0, 0 };  // resident narrow-matmul blocks per SM for K = 1, 2, 4, 8 and the tensor-core kernel
    int mvm_rb[5] = { 256, 256, 256, 512, 256 }, mvm_pfd[5] = { 1, 1, 1, 0, 1 };   // and their rows per block, groups loaded before waiting
    double pf_frac[4] = { 0.2, 1.0, 0.2, 0.2 };      // bytes prefetched before matrix A, B, C, D of a layer, as a fraction of it
    size_t pf_cap = 0;                               // and at most this many (a third of L2); off below 64 MB of L2 (T4, A10, L4: lost or even)
    ssq_t* ssq = nullptr;                            // [2*64+2][KMAX] sums of squares, one slot per norm input
    ssq_t* slot(int s) { return ssq + (size_t) s * KMAX; }
    float rope_base = 1e7f;
    int asp = 128, asmax = 32, as_nb = 1, as_hb = 3, as_ver = 2, cc_major = 0; float2* aml = nullptr;
    float* mtp_part = nullptr; float2* mtp_ml = nullptr;                                 // MTP head attention: split partials
    int aw2_ver = 2, aw2_hpb = 6, aw2_occ = 1, aw2_smax = 1, aw2_splits = 0;          // wide-step attention: kernel, heads per block, blocks per SM, splits (cap, forced)  // narrow-step attention: positions per split, splits for the whole context, (max, sum) per split
    int cur = 0;                                     // active recurrent-state copy
    size_t dev_bytes = 0;
    bool kv8 = false;                                // TR_KV8=1: 8-bit K/V cache (int8 + an FP16 scale per 32 dims; layout at attn_prep_kernel)
    // KV format: FP16 up to a context of 8192 (bit-exact with earlier builds), 8-bit above it; TR_KV8=0 / 1 forces either
    bool kv8_env() const { const char* v = getenv("TR_KV8"); return v ? atoi(v) != 0 : ctx > 8192; }
    size_t kv_bytes() const { return kv8 ? (size_t) 4 * ctx * (256 + 16) : (size_t) 4 * ctx * 256 * 2; }   // one of K, V of a layer
    double spec_hist[16] = {0};                      // rounds of the last tr_generate call by accepted drafts
    // adaptive draft length (tr_generate), kept across calls: measured round time by (context bucket, drafts) with sample counts, and
    // decayed acceptance counts (successes, trials) by draft position; host seconds spent capturing CUDA graphs (out of round times)
    // (index d + KREC * s: d drafts and s draft-tree leaves)
    double sp_t[8][KREC * KREC] = {}; int sp_n[8][KREC * KREC] = {};
    double lf_s[KREC] = {}, lf_c[KREC] = {};                         // leaves: decayed (kept, tried) by depth
    double sp_s[KREC] = {}, sp_c[KREC] = {};
    double sp_kk[KREC * KREC] = {}, sp_tt[KREC * KREC] = {}, sp_nn[KREC * KREC] = {};     // by (drafts, leaves): decayed tokens kept, seconds, rounds
    double cap_sec = 0; int cap_n = 0;
    // TR_SPEC_RANK=1 (measurement): per draft position, rank of the verified token among the draft logits and its relation to the top-2 margin
    const bool rank_on = getenv("TR_SPEC_RANK") != nullptr; float* rank_buf = nullptr; double rank_st[KREC][48] = {};

    unsigned packed_launches = 0;
    unsigned paired_launches = 0;  // host dispatch count for the parity benchmark
    bool exact_grid = false;
    bool grid_decode() const { return exact_grid && batch_max_len; }
    int kmax = KMAX;                                 // widest step (prefill width); below KMAX in the low-VRAM mode
    KvVm kvm;                                        // growable KV caches (see KvVm)
    const int kv_lead = getenv("TR_KV_LEAD") ? std::max(KMAX, atoi(getenv("TR_KV_LEAD"))) : KMAX;   // positions mapped ahead of a step
    void kv_alloc(half** p, const char* tag) {
        const size_t kvb = kv_bytes(); dev_bytes += kvb;
        if (kvm.on) { *p = kvm.alloc(); return; }
        MemTag t_(tag); CK(cudaMalloc(p, kvb)); CK(cudaMemset(*p, 0, kvb));
    }
    // positions 0 .. n - 1 of every KV cache usable (mapped); called by the host before the steps and MTP rows that reach them
    void kv_ensure(int n) { if (kvm.on && (size_t) n > kvm.mapped_pos) kvm.ensure(std::min(n, ctx), st); }
    float* dalloc(size_t n) { float* d; CK(cudaMalloc(&d, n * 4)); dev_bytes += n * 4; return d; }

    int auto_parts(int chunks, int G, int lo) const { int want = (PARTS_Q * n_sm / 4 + chunks - 1) / chunks; if (want < lo) want = lo; if (want > G) want = G; return want; }
    // column partitions of a matrix for steps of 1..8 tokens: the same for all of them (bit-identical results), and at least G / 20
    // because the 8-token kernel holds at most 20 activation records per token in shared memory.  The lm head is never split.
    int narrow_parts(int chunks, int G) const { return chunks > 100 ? 1 : auto_parts(chunks, G, (G + 19) / 20); }

    // column partitions (0: narrow_parts) and folds of the narrow steps for matrices A, B, C, D of a layer, set per card in load();
    // TR_PARTS=a,b,c,d / TR_FOLD=a,b,c,d / TR_KFOLD override them (results change with them, but stay the same for every step width)
    int parts_set[4] = { 0, 0, 0, 0 }, fold_set[4] = { 1, 1, 1, 1 };
    // fused matrix: rows of several tensors stacked, all sharing the same column count
    void load_mvm(Mvm& m, const std::vector<const gguf::Tensor*>& ts, int which) {
        int rows = 0, cols = (int) ts[0]->ne[0]; for (auto* t : ts) rows += (int) t->ne[1];
        m.rows = rows; m.cols = cols; m.chunks = (rows + CH - 1) / CH;
        m.parts = narrow_parts(m.chunks, cols / 128);
        if (which >= 0) {
            if (parts_set[which] > 0) m.parts = std::min(cols / 128, std::max(parts_set[which], (cols / 128 + 19) / 20));
            const int f = std::min(fold_set[which], m.parts); m.fold = f >= 8 ? 8 : (f >= 4 ? 4 : (f >= 2 ? 2 : 1));   // 1, 2, 4, 8
            m.parts = std::min(cols / 128, (m.parts + m.fold - 1) / m.fold * m.fold);       // whole folds where the columns allow
            m.kfold = kfold_set[which];
        }
        m.yrows = m.chunks * CH;
        const int G = cols / 128;
        const size_t words = (size_t) m.chunks * G * 7 * CH;
        std::vector<u32> host(words, 0u);
        std::vector<const uint8_t*> rowptr(rows);
        { int r = 0; for (auto* t : ts) for (int i = 0; i < (int) t->ne[1]; ++i) rowptr[r++] = t->data + (size_t) i * G * 28; }
        const int nth = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> th;
        for (int tt = 0; tt < nth; ++tt) th.emplace_back([&, tt] {
            for (int c = tt; c < m.chunks; c += nth) {
                u32* dst = host.data() + (size_t) c * G * 7 * CH;
                for (int r = 0; r < CH; ++r) {
                    const int gr = c * CH + r; if (gr >= rows) break;
                    const uint8_t* s = rowptr[gr];
                    for (int g = 0; g < G; ++g) {
                        const u32* q = (const u32*) (s + (size_t) g * 28);
                        for (int wi = 0; wi < 7; ++wi) { u32 v; memcpy(&v, q + wi, 4); dst[((size_t) g * 7 + wi) * CH + r] = v; }
                    }
                }
            }
        });
        for (auto& t : th) t.join();
        m.w = (u32*) g_wpool.take(words * 4); m.bytes = words * 4; dev_bytes += words * 4;
        CK(cudaMemcpy(m.w, host.data(), words * 4, cudaMemcpyHostToDevice));
    }
    Q4 load_q4(const std::vector<const gguf::Tensor*>& ts) {
        Q4 q; q.cols = (int) ts[0]->ne[0]; q.nblk = q.cols / 32; q.rows = 0; for (auto* t : ts) q.rows += (int) t->ne[1];
        std::vector<const uint8_t*> rowptr; for (auto* t : ts) for (int i = 0; i < (int) t->ne[1]; ++i) rowptr.push_back(t->data + (size_t) i * q.nblk * 18);
        const int R = q.rows, N = q.nblk;
        std::vector<u32> nib((size_t) N * 4 * R); std::vector<half> sc((size_t) N * R);
        std::vector<std::thread> th; const int nth = std::max(1u, std::thread::hardware_concurrency());
        for (int tt = 0; tt < nth; ++tt) th.emplace_back([&, tt] {
            for (int r = tt; r < R; r += nth) {
                const uint8_t* s = rowptr[r];
                for (int b = 0; b < N; ++b) {
                    uint16_t h; memcpy(&h, s + b * 18, 2); __half_to_halfword(sc, (size_t) b * R + r, h);
                    for (int w = 0; w < 4; ++w) { u32 v; memcpy(&v, s + b * 18 + 2 + w * 4, 4); nib[((size_t) b * 4 + w) * R + r] = v; }
                }
            }
        });
        for (auto& x : th) x.join();
        q.nib = (u32*) g_wpool.take(nib.size() * 4); CK(cudaMemcpy(q.nib, nib.data(), nib.size() * 4, cudaMemcpyHostToDevice));
        q.sc = (half*) g_wpool.take(sc.size() * 2); CK(cudaMemcpy(q.sc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        dev_bytes += nib.size() * 4 + sc.size() * 2;
        return q;
    }
    static void __half_to_halfword(std::vector<half>& v, size_t i, uint16_t bits) { memcpy(&v[i], &bits, 2); }

    size_t mem_base = 0;                             // device bytes in use after the CUDA context was created (cudaMemGetInfo)
    static size_t mem_used() { size_t fr = 0, to = 0; CK(cudaMemGetInfo(&fr, &to)); return to - fr; }
    void load(const char* path, int ctx_, bool with_mtp) {
        CK(cudaFree(0)); mem_base = mem_used();
        // per-thread stack: the context reserves the default 1 KB for every resident thread of the GPU (30 MB on a T4, more on big
        // GPUs); the kernels here need at most ~100 bytes (the driver raises the limit for a launch that needs more).  TR_STACK=bytes
        { const char* v = getenv("TR_STACK"); const size_t sb = v ? (size_t) atol(v) : 256; if (sb) CK(cudaDeviceSetLimit(cudaLimitStackSize, sb)); }
        g_memby["info:ctx_after_stack_limit"] = mem_used();
        f.open(path);
        ctx = ctx_;
        kv8 = kv8_env();
        { cudaDeviceProp pr; int dev; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev)); n_sm = pr.multiProcessorCount; cc = pr.major * 10 + pr.minor; cc_major = pr.major; g_pdl = pr.major >= 9 && !getenv("TR_NOPDL"); pf_cap = (size_t) pr.l2CacheSize / 3; pf_on = pr.l2CacheSize >= (64 << 20);
          // narrow steps of 2..4 tokens: the vector-load dp4a kernel is faster than the tensor-core one up to sm_89 (whole steps,
          // T4 / A10 / L4), and at 2 tokens on the RTX 5090; wider steps use the tensor-core kernel (its K = 1 partitions also give
          // every row's logits)
          if (g_mma_min < 0) g_mma_min = pr.major < 9 ? 5 : 3;
          // tensor-core narrow steps: activation window (groups) that leaves room for 2 blocks per SM (the register limit)
          mma_wg = std::max(4, std::min(24, (int) ((pr.sharedMemPerMultiprocessor / 2 - 8192 * (g_mma_rt == 2 ? 2 : 1) - 1024) / (MMA_GB * 16)))); }
        rope_base = (float) f.num("qwen35.rope.freq_base", 1e7);
        const auto& vw = f.kv.at("prism.hadamard.sign_widths").nums; const auto& sv = f.kv.at("prism.hadamard.sign_values").nums;
        size_t o = 0;
        for (size_t i = 0; i < vw.size(); ++i) {
            const int w = (int) vw[i]; const int idx = w == 5120 ? 0 : (w == 6144 ? 1 : 2);
            std::vector<float> s(w); for (int j = 0; j < w; ++j) s[j] = (float) sv[o + j]; o += w;
            sign_host[idx] = s; signs[idx] = upload_f32(s.data(), w);
        }
        CK(cudaStreamCreate(&st));
        CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking)); CK(cudaEventCreateWithFlags(&ev_main, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_side, cudaEventDisableTiming));
        {
            const char* e = getenv("TR_PF");                                     // TR_PF=0: off; TR_PF=a,b,c,d: on, with these fractions
            if (e) { pf_on = strcmp(e, "0") != 0; if (pf_on) sscanf(e, "%lf,%lf,%lf,%lf", &pf_frac[0], &pf_frac[1], &pf_frac[2], &pf_frac[3]); }
            // folds of 4 on GPUs with many SMs (26 -> 7 partial results of the 5120-row matrices: their prep needs no sumres pass,
            // and the 1-token matmuls that write them run as many warps as before); in the kernel for 1 token, and for steps of up to
            // 4 tokens of the 5120-row matrices (others: summed in runs by the readers).  Smaller GPUs have <= 11 partitions: no fold.
            if (n_sm >= 128) for (int i = 0; i < 4; ++i) { fold_set[i] = 4; kfold_set[i] = (i & 1) ? 0x0F : 0x01; }
            if (const char* v = getenv("TR_PARTS")) sscanf(v, "%d,%d,%d,%d", &parts_set[0], &parts_set[1], &parts_set[2], &parts_set[3]);
            if (const char* v = getenv("TR_FOLD")) sscanf(v, "%d,%d,%d,%d", &fold_set[0], &fold_set[1], &fold_set[2], &fold_set[3]);
            if (const char* v = getenv("TR_KFOLD")) {                   // per matrix A, B, C, D: the token counts, e.g. "1,12,1,12"
                int w = 0; for (int i = 0; i < 4; ++i) kfold_set[i] = 0;
                for (const char* c = v; *c && w < 4; ++c) { if (*c == ',') ++w; else if (*c >= '1' && *c <= '8') kfold_set[w] |= 1 << (*c - '1'); }
            }
            // resident blocks of the narrow matmul actually launched for K = 1, 2, 4, 8, its rows per block and groups loaded before waiting
            if (n_sm >= 128) { mvm_res[0] = mvm_occ<1, MVM_K1_BIG>(); mvm_rb[0] = mvm_rpb<MVM_K1_BIG>(); mvm_pfd[0] = mvm_pf<MVM_K1_BIG>(); mvm_nt[0] = mvm_ntt<MVM_K1_BIG>(); }
            else {
                mvm_res[0] = cc < 80 ? mvm_occ_mb<1, MVM_K1_NT, MVM_K1_RPT, MVM_K1_PFD, 8>() : mvm_occ<1, MVM_K1_NT, MVM_K1_RPT, MVM_K1_PFD>();
                mvm_rb[0] = MVM_K1_NT * MVM_K1_RPT; mvm_pfd[0] = MVM_K1_PFD; mvm_nt[0] = MVM_K1_NT;
            }
            mvm_nt[1] = MVM_K2_NT; mvm_nt[2] = MVM_K4_NT; mvm_nt[3] = MVM_K8_NT;
            mvm_res[1] = mvm_occ<2, MVM_K2_NT, MVM_K2_RPT, MVM_K2_PFD>(); mvm_rb[1] = MVM_K2_NT * MVM_K2_RPT; mvm_pfd[1] = MVM_K2_PFD;
            mvm_res[2] = mvm_occ<4, MVM_K4_NT, MVM_K4_RPT, MVM_K4_PFD>(); mvm_rb[2] = MVM_K4_NT * MVM_K4_RPT; mvm_pfd[2] = MVM_K4_PFD;
            mvm_res[3] = mvm_occ<8, MVM_K8_NT, MVM_K8_RPT, MVM_K8_PFD>(); mvm_rb[3] = MVM_K8_NT * MVM_K8_RPT; mvm_pfd[3] = MVM_K8_PFD;
            {
                const size_t sm = (size_t) mma_wg * MMA_GB * 16;
                if (g_mma_rt == 2) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mvm_res[4], mvm_mma_kernel<2, false>, 256, sm));
                else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mvm_res[4], mvm_mma_kernel<1, false>, 256, sm));
                mvm_rb[4] = 256 * (g_mma_rt == 2 ? 2 : 1);
            }
        }
        kvm.init(ctx, kv_bytes(), kv8);
        // TR_LOWVRAM=1: prefill steps of at most 32 tokens (TR_LOWVRAM=n: n, 16..128), with their activation buffers sized to match
        if (const char* v = getenv("TR_LOWVRAM")) { const int n = atoi(v); kmax = n <= 1 ? 32 : std::max(16, std::min(KMAX, n)); }
        const int NL = 64;
        L.resize(NL);
        {
            size_t need = 0;
            auto mvm_b = [&](std::initializer_list<const gguf::Tensor*> ts) { int rows = 0; for (auto* t : ts) rows += (int) t->ne[1]; const size_t G = (*ts.begin())->ne[0] / 128; const size_t b = (size_t) ((rows + CH - 1) / CH) * G * 7 * CH * 4; need += (b + 255) & ~(size_t) 255; };
            auto q4_b = [&](std::initializer_list<const gguf::Tensor*> ts) { size_t R = 0; for (auto* t : ts) R += t->ne[1]; const size_t N = (*ts.begin())->ne[0] / 32; need += ((N * 4 * R * 4) + 255) & ~(size_t) 255; need += ((N * R * 2) + 255) & ~(size_t) 255; };
            for (int il = 0; il < NL; ++il) {
                const std::string p = "blk." + std::to_string(il) + "."; auto T = [&](const std::string& n) { return &f.get(p + n); };
                if (((il + 1) % 4) != 0) { mvm_b({ T("attn_qkv.weight"), T("attn_gate.weight") }); mvm_b({ T("ssm_out.weight") }); }
                else { mvm_b({ T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight") }); mvm_b({ T("attn_output.weight") }); }
                mvm_b({ T("ffn_gate.weight"), T("ffn_up.weight") }); mvm_b({ T("ffn_down.weight") });
            }
            mvm_b({ &f.get("output.weight") });
            const size_t need_trunk = need;
            if (with_mtp && f.find("blk.64.nextn.eh_proj.weight")) {
                const std::string p = "blk.64.";
                auto T = [&](const char* n) { return &f.get(p + n); };
                q4_b({ T("nextn.eh_proj.weight") }); q4_b({ T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight") }); q4_b({ T("attn_output.weight") });
                q4_b({ T("ffn_gate.weight"), T("ffn_up.weight") }); q4_b({ T("ffn_down.weight") });
            }
            { MemTag t_("weights"); g_wpool.arena(need); }
            g_memby["info:weights_mtp_head"] = need - need_trunk;
        }
        auto up = [&](const gguf::Tensor* t) { MemTag t_("norms"); auto v = to_f32(*t); dev_bytes += v.size() * 4; return upload_f32(v.data(), v.size()); };
        for (int il = 0; il < NL; ++il) {
            Layer& y = L[il]; const std::string p = "blk." + std::to_string(il) + ".";
            auto T = [&](const std::string& n) -> const gguf::Tensor* { return &f.get(p + n); };
            y.attn_norm = up(T("attn_norm.weight")); y.post_norm = up(T("post_attention_norm.weight"));
            const bool recr = ((il + 1) % 4) != 0; y.recr = recr;
            if (recr) {
                load_mvm(y.A, { T("attn_qkv.weight"), T("attn_gate.weight") }, 0);
                load_mvm(y.B, { T("ssm_out.weight") }, 1);
                y.ssm_norm = up(T("ssm_norm.weight")); y.dt_bias = up(T("ssm_dt.bias")); y.ssm_a = up(T("ssm_a")); y.conv_k = up(T("ssm_conv1d.weight"));
                { MemTag t_("norms"); y.wb = upload_half(to_f32(*T("ssm_beta.weight"))); y.wa = upload_half(to_f32(*T("ssm_alpha.weight"))); dev_bytes += 2 * (size_t) 48 * D_MODEL * 2; }
                const size_t cb = (size_t) 3 * QKV * 4, sbytes = (size_t) 48 * 128 * 128 * 4;
                // plain decode updates the state in place; speculation keeps a checkpoint, so it needs a second copy
                for (int c = 0; c < 2; ++c) {
                    if (c == 1 && !with_mtp) { y.conv[1] = y.conv[0]; y.gdn[1] = y.gdn[0]; break; }
                    MemTag t_(c ? "gdn_state_ckpt" : "gdn_state"); CK(cudaMalloc(&y.conv[c], cb)); CK(cudaMemset(y.conv[c], 0, cb)); dev_bytes += cb;
                    CK(cudaMalloc(&y.gdn[c], sbytes)); CK(cudaMemset(y.gdn[c], 0, sbytes)); dev_bytes += sbytes;
                }
                if (with_mtp) { MemTag t_("rec_conv"); CK(cudaMalloc(&y.rec_conv, (size_t) KREC * QKV * 4)); dev_bytes += (size_t) KREC * QKV * 4; }
                { MemTag t_("g_raw"); CK(cudaMalloc(&y.g_raw, (size_t) kmax * GATE96 * 4)); dev_bytes += (size_t) kmax * GATE96 * 4; }
            } else {
                load_mvm(y.A, { T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight") }, 0);
                load_mvm(y.B, { T("attn_output.weight") }, 1);
                y.qnorm = up(T("attn_q_norm.weight")); y.knorm = up(T("attn_k_norm.weight"));
                kv_alloc(&y.kc, "kv"); kv_alloc(&y.vc, "kv");
            }
            load_mvm(y.C, { T("ffn_gate.weight"), T("ffn_up.weight") }, 2);
            load_mvm(y.D, { T("ffn_down.weight") }, 3);
        }
        for (int il = 0; il < 64; ++il) { tg.rec[il] = L[il].rec_conv; tg.g[il] = L[il].g_raw; tg.kc[il] = L[il].kc; tg.vc[il] = L[il].vc; }
        { MemTag t_("norms"); auto v = to_f32(f.get("output_norm.weight")); out_norm = upload_f32(v.data(), v.size()); dev_bytes += v.size() * 4; }
        load_mvm(out, { &f.get("output.weight") }, -1);
        n_vocab = out.rows;
        MemTag tw_("work:misc");
        rx = dalloc((size_t) kmax * D_MODEL); irms = dalloc(KMAX); CK(cudaMalloc(&ssq, (size_t) (2 * 64 + 2) * KMAX * sizeof(ssq_t)));
        { MemTag t_("work:act8"); CK(cudaMalloc(&A, (size_t) KMAX * (D_FF / 128) * 160)); CK(cudaMalloc(&d8, (size_t) KMAX * (D_FF / 128) * 16)); CK(cudaMalloc(&sa, (size_t) KMAX * (D_FF / 128) * 16)); }
        const char* exact = getenv("TR_BATCH_EXACT");
        const char* wide = getenv("TR_BATCH_WIDE");
        exact_grid = exact && atoi(exact) == 1 && !(wide && atoi(wide) == 1) && mma_ok(8);
        wide_cap = 0; for (auto& y : L) for (Mvm* m : { &y.A, &y.B, &y.C, &y.D }) wide_cap = std::max(wide_cap, m->yrows);
        { MemTag t_("work:attn_ml"); attn_setup(); }
        { MemTag t_("work:ybuf"); size_t mx = attn_part_floats();                  // also holds the split attention's partial outputs
          size_t decode = 0;
          for (auto& y : L) for (Mvm* m : { &y.A, &y.B, &y.C, &y.D }) {
              for (int k : { 4, 8, kmax }) mx = std::max(mx, (size_t) eff_parts(*m, k) * m->yrows * k);
              if (exact_grid) decode = std::max(decode, (size_t) eff_parts(*m, 1) * m->yrows * kmax);
          }
          // Extra decode partials must not change the split order of a prompt.
          ybuf = dalloc(std::max(mx, decode));
          aw2_smax = (int) std::max<size_t>(1, std::min<size_t>(8, mx / ((size_t) kmax * 24 * 258))); }
        { MemTag t_("work:logits"); y_logits = dalloc((size_t) KLOG * out.yrows); }
        { MemTag t_("work:qkv_gout_gated"); qkv = dalloc((size_t) kmax * QKV); gout = dalloc((size_t) kmax * D_INNER); gated = dalloc((size_t) kmax * D_INNER); }
        zsum = dalloc((size_t) 8 * (QKV + D_INNER));
        // attention layers use the recurrent layers' scratch (24 x 256 = 6144 = D_INNER values per token each)
        Q = gout; gate = gated; attn_out = qkv;
        { MemTag t_("work:hlast"); hlast = dalloc((size_t) kmax * D_MODEL); }
        CK(cudaMalloc(&am, (size_t) KMAX * sizeof(ssq_t))); CK(cudaHostAlloc(&am_host, (size_t) KMAX * sizeof(ssq_t), cudaHostAllocDefault));
                CK(cudaHostAlloc(&logits_host, (size_t) KLOG * n_vocab * 4, cudaHostAllocDefault));
        if (with_mtp && f.find("blk.64.nextn.eh_proj.weight")) { MemTag t_("mtp:misc"); load_mtp(); }
    }

    void load_mtp() {
        Mtp& m = mtp; const std::string p = "blk.64.";
        auto T = [&](const std::string& n) -> const gguf::Tensor& { return f.get(p + n); };
        auto up = [&](const gguf::Tensor& t) { MemTag t_("mtp:norms"); auto v = to_f32(t); dev_bytes += v.size() * 4; return upload_f32(v.data(), v.size()); };
        m.eh = load_q4({ &T("nextn.eh_proj.weight") }); m.qkv = load_q4({ &T("attn_q.weight"), &T("attn_k.weight"), &T("attn_v.weight") });
        m.wo = load_q4({ &T("attn_output.weight") }); m.gu = load_q4({ &T("ffn_gate.weight"), &T("ffn_up.weight") }); m.down = load_q4({ &T("ffn_down.weight") });
        m.enorm = up(T("nextn.enorm.weight")); m.hnorm = up(T("nextn.hnorm.weight")); m.attn_norm = up(T("attn_norm.weight")); m.post_norm = up(T("post_attention_norm.weight"));
        m.head_norm = up(T("nextn.shared_head_norm.weight")); m.qnorm = up(T("attn_q_norm.weight")); m.knorm = up(T("attn_k_norm.weight"));
        kv_alloc(&m.kc, "mtp:kv"); kv_alloc(&m.vc, "mtp:kv");      // zeroed: unwritten rows (position 0) are read, masked, by the split kernel
        CK(cudaMalloc(&mtp_part, (size_t) 24 * asmax * 256 * 4)); CK(cudaMalloc(&mtp_ml, (size_t) 24 * asmax * sizeof(float2))); dev_bytes += (size_t) 24 * asmax * 1032;
        m.b_e = dalloc(D_MODEL); m.b_en = dalloc(D_MODEL); m.b_cat = dalloc(2 * D_MODEL); m.y0 = dalloc(D_MODEL); m.yn = dalloc(D_MODEL); m.yq = dalloc(14336);
        m.y1 = dalloc(D_MODEL); m.pn = dalloc(D_MODEL); m.fg = dalloc(2 * (size_t) D_FF); m.fu = m.fg + D_FF; m.fs = dalloc(D_FF); m.y2 = dalloc(D_MODEL); m.h_next = dalloc(D_MODEL);
        m.Q = dalloc(24 * 256); m.gateb = dalloc(D_INNER); m.attn_out = dalloc(D_INNER); m.wo_out = dalloc(D_MODEL); CK(cudaMalloc(&m.slots, 16 * sizeof(ssq_t)));
        m.y_logits = dalloc(out.yrows);
        m.ok = true;
        // draft head over the first nv_draft tokens (TR_DRAFT_VOCAB, default the whole vocabulary; 0 = host-driven drafts), with their
        // embedding rows (see draft_ndev below).  A head over only the first
        // 64K ids is ~5% faster on short chat prompts but loses most drafts on long contexts, where many tokens lie above 64K
        nv_draft = getenv("TR_DRAFT_VOCAB") ? atoi(getenv("TR_DRAFT_VOCAB")) : n_vocab;
        if (nv_draft > n_vocab) nv_draft = n_vocab;
        if (nv_draft > 0) {
            draft_yrows = (nv_draft + 255) / 256 * 256;
            draft_parts = std::max(1, std::min(8, (2 * n_sm + draft_yrows / 256 - 1) / (draft_yrows / 256)));
            if ((size_t) draft_parts * draft_yrows > (size_t) out.yrows) draft_parts = std::max(1, out.yrows / draft_yrows);
            const gguf::Tensor& t = f.get("token_embd.weight");
            // embedding rows of drafted ids: all in mapped pinned host memory (one 1120-byte row per draft, read over the bus: no
            // measurable cost, 70 MB of VRAM saved); TR_DRAFT_NDEV=n keeps the first n ids in VRAM
            draft_ndev = std::min(nv_draft, getenv("TR_DRAFT_NDEV") ? atoi(getenv("TR_DRAFT_NDEV")) : 0);
            if (draft_ndev > 0) {
                { MemTag t_("mtp:tok_table"); CK(cudaMalloc(&tok_table, (size_t) draft_ndev * 1120)); } dev_bytes += (size_t) draft_ndev * 1120;
                CK(cudaMemcpy(tok_table, t.data, (size_t) draft_ndev * 1120, cudaMemcpyHostToDevice));
            }
            if (nv_draft > draft_ndev) {
                const size_t hb = (size_t) (nv_draft - draft_ndev) * 1120;
                CK(cudaHostAlloc(&tok_htable, hb, cudaHostAllocMapped)); memcpy(tok_htable, t.data + (size_t) draft_ndev * 1120, hb);
                CK(cudaHostGetDevicePointer((void**) &tok_htable_d, tok_htable, 0));
            }
        }
        CK(cudaMalloc(&d_tok, 64 * sizeof(int))); CK(cudaMalloc(&am_d, 8 * sizeof(ssq_t))); CK(cudaMemset(am_d, 0, 8 * sizeof(ssq_t)));
        CK(cudaMalloc(&d_mpos, 64 * sizeof(int))); CK(cudaHostAlloc(&h_tok, 128 * sizeof(int), cudaHostAllocDefault));
        CK(cudaMalloc(&h_last, D_MODEL * 4));
        if (rank_on && nv_draft > 0) CK(Pool::raw((void**) &rank_buf, (size_t) KREC * draft_yrows * 4));
    }
    // ---- MTP drafts driven by the GPU (nv_draft > 0)
    int nv_draft = 0, draft_yrows = 0, draft_parts = 1, draft_ndev = 0;
    unsigned char* tok_table = nullptr;              // PTQ1_0 embedding rows of the draft vocabulary below draft_ndev (device)
    unsigned char* tok_htable = nullptr; unsigned char* tok_htable_d = nullptr;   // the rest (pinned host, and its device address)
    int* d_tok = nullptr; int* d_mpos = nullptr; int* h_tok = nullptr; ssq_t* am_d = nullptr; float* h_last = nullptr;
    std::map<int, cudaGraphExec_t> dgraphs, rgraphs;

    // host-side embedding lookup with the inverse Hadamard applied
    void embed(int tok, float* out_) {
        const gguf::Tensor& t = f.get("token_embd.weight");
        const uint8_t* row = t.data + (size_t) tok * 40 * 28;
        float x[D_MODEL];
        for (int g = 0; g < 40; ++g) {
            const uint8_t* b = row + g * 28; uint16_t h; memcpy(&h, b + 26, 2);
            float d; { uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, o; if (e == 0) o = s; else o = s | ((e + 112) << 23) | (m << 13); memcpy(&d, &o, 4); }
            for (int i = 0; i < 128; ++i) {
                int byte, n;
                if (i < 80) { byte = i & 15; n = i >> 4; } else if (i < 120) { byte = 16 + ((i - 80) & 7); n = (i - 80) >> 3; } else { byte = 24 + ((i - 120) & 1); n = (i - 120) >> 1; }
                uint32_t q = b[byte]; for (int r = 0; r < n; ++r) q = (q * 3) & 0xFF;
                x[g * 128 + i] = (float) ((int) ((q * 3) >> 8) - 1) * d;
            }
        }
        const float* sg = sign_host[0].data();
        for (int b = 0; b < 5; ++b) {
            float* s = x + b * 1024;
            for (int h = 1; h < 1024; h *= 2)
                for (int i = 0; i < 1024; i += 2 * h) for (int j = i; j < i + h; ++j) { const float p = s[j], q = s[j + h]; s[j] = p + q; s[j + h] = p - q; }
            for (int i = 0; i < 1024; ++i) out_[b * 1024 + i] = s[i] * 0.03125f * sg[b * 1024 + i];
        }
    }

    unsigned char* tok_rows = nullptr; unsigned char* tok_ring = nullptr; unsigned ring_n = 0; int* d_pos = nullptr;
    // upload the PTQ1_0 rows of K tokens (and, if pos >= 0, the step position to d_pos); the pinned ring has 8 slots and is drained
    // by a sync every 4 uses
    void tok_alloc() {                               // token rows and the step position on the device, their pinned upload ring
        const size_t rows = (size_t) KMAX * 1120;
        if (!tok_rows) { MemTag t_("work:tok_rows"); CK(cudaMalloc(&tok_rows, rows + 16)); d_pos = (int*) (tok_rows + rows); CK(cudaHostAlloc(&tok_ring, 8 * (rows + 16), cudaHostAllocDefault)); }
    }
    void embed_upload(const int* toks, int K, int pos) {
        const size_t rb = 1120, rows = (size_t) KMAX * rb, slotb = rows + 16;
        tok_alloc();
        if ((ring_n & 3) == 0) CK(cudaStreamSynchronize(st));
        unsigned char* h = tok_ring + (size_t) (ring_n++ & 7) * slotb;
        const gguf::Tensor& t = f.get("token_embd.weight");
        for (int k = 0; k < K; ++k) memcpy(h + (size_t) k * rb, t.data + (size_t) toks[k] * rb, rb);
        CK(cudaMemcpyAsync(tok_rows, h, (size_t) K * rb, cudaMemcpyHostToDevice, st));
        if (pos >= 0) { memcpy(h + rows, &pos, 4); CK(cudaMemcpyAsync(d_pos, h + rows, 4, cudaMemcpyHostToDevice, st)); }
    }
    void embed_gpu(const int* toks, int K, float* dst) {
        embed_upload(toks, K, -1);
        embed_kernel<<<dim3(5, K), 256, 0, st>>>(tok_rows, signs[0], dst);
    }
    static int tile_override() {
        static const int tiles = [] {
            const char* value = getenv("TR_MMA_TILES");
            return value ? (atoi(value) == 2 ? 2 : 1) : 0;
        }();
        return tiles;
    }
    bool small_test() const {
#ifdef TR_PACK_TEST
        return cc == 75 || cc == 86 || cc == 89 || cc == 120;
#else
        return false;
#endif
    }
    bool packed_grid(int K) const {
        return grid_decode() && ((cc == 103 && mma_wg >= 20) || small_test()) && g_mma_rt == 1 && !tile_override()
            && (K == 8 || (K >= 16 && K <= 128 && K % 16 == 0));
    }
    bool partial_grid(int K) const {
        return grid_decode() && cc == 103 && mma_wg >= 20 && g_mma_rt == 1 && !tile_override()
            && K % 16 != 0 && ((K >= 9 && K <= 15) || (K >= 25 && K <= 127));
    }
    // --- launches ---
    void prep(int mode, const float* src, int n, int ncols, int parts, int yrows, const float* sgn, const float* w, int upoff, const float* yp, int K, ssq_t* ss = nullptr, int grp = 1) {
        PrepArgs a{}; a.src = (float*) src; a.ssq = ss; a.w = w; a.signs = sgn; a.yp = yp; a.parts = parts; a.yrows = yrows; a.upoff = upoff; a.n = n; a.G = ncols / 128; a.wide = K > 8 && !grid_decode(); a.A = A; a.d8 = d8; a.sa = sa;
        if (partial_grid(K)) {
#define PACK_GO(G_) klaunch(K <= 8, prep_kernel<G_, true, true>, dim3(n / 1024, K), dim3(256), 0, st, a, mode)
            GRP_SW(grp, PACK_GO)
#undef PACK_GO
            return;
        }
        if (packed_grid(K)) {
#define PACK_GO(G_) klaunch(K <= 8, prep_kernel<G_, true>, dim3(n / 1024, K), dim3(256), 0, st, a, mode)
            GRP_SW(grp, PACK_GO)
#undef PACK_GO
            return;
        }
#define PREP_GO(G_) klaunch(K <= 8, prep_kernel<G_>, dim3(n / 1024, K), dim3(256), 0, st, a, mode)
        GRP_SW(grp, PREP_GO)
#undef PREP_GO
    }
    // residual update + RMS-norm input of the next block: adds the partial results of matrix m (null = nothing pending)
    void prep_norm(const Mvm* m, const float* w, int K, ssq_t* ss) {
        const int parts = m ? out_parts(*m, K) : 0, grp = m ? out_grp(*m, K) : 1;
        if (K <= 8 && parts >= PS_SPLIT) {                       // many partitions: summed by many blocks first (the same order)
#define SR_GO(G_) klaunch(true, sumres_kernel<G_>, dim3(D_MODEL / 256, K), dim3(256), 0, st, rx, (const float*) ybuf, (int) D_MODEL, parts, m->yrows)
            GRP_SW(grp, SR_GO)
#undef SR_GO
            prep(0, rx, D_MODEL, D_MODEL, 0, 0, signs[0], w, 0, ybuf, K, ss);
        } else prep(0, rx, D_MODEL, D_MODEL, parts, m ? m->yrows : 0, signs[0], w, 0, ybuf, K, ss, grp);
    }
    // column partitions used for K tokens (wider steps allow fewer groups per block because shared memory holds K activation records)
    // wide steps: column partitions that fill the SMs best (a block per SM at a time), without more partial rows than the largest matrix has
    // wide steps: column partitions that fill the SMs best (a block per SM at a time), without more partial rows than the largest matrix
    // has.  Blocks of 7 warps (224 rows) fill 170 SMs better than 8, but measured slower on the RTX 5090, so only 8 is offered
    int wide_cfg(int yrows, int G, int* nw_out = nullptr) const {
        int best = 1, bnw = 8; double be = 0;
        static const int nw_only = getenv("TR_WIDE_NW") ? atoi(getenv("TR_WIDE_NW")) : 0;
        for (int nw : { 8, 4 }) {                           // 4 warps (128 rows): the small matrices fill many SMs better (measured
            if (nw_only ? nw != nw_only : (nw == 4 && n_sm < 128)) continue;   // faster on the RTX 5090, slower on T4, L4, A10)
            const int nb = (yrows + WIDE_ROWS(nw) - 1) / WIDE_ROWS(nw);
            for (int p = 1; p * yrows <= wide_cap && G / p >= 8; ++p) {
                const double e = (double) yrows / WIDE_ROWS(nw) * p / ((double) n_sm * ((nb * p + n_sm - 1) / n_sm));
                if (e > be + 0.01) { be = e; best = p; bnw = nw; }
            }
        }
        if (nw_out) *nw_out = bnw;
        return best;
    }
    int wide_parts(const Mvm& m, int K) const { (void) K; return wide_cfg(m.yrows, m.cols / 128); }
    int eff_parts(const Mvm& m, int K) const {
        if (K > 8) return grid_decode() ? eff_parts(m, 1) : wide_parts(m, K);
        if (mma_ok(K)) K = 1;                               // the tensor-core kernel stages activations in windows: K = 1 partitions (bit-identical sums)
        const int G = m.cols / 128; const int lim = K > 4 ? 20 : 40; return std::min(G, std::max(m.parts, (G + lim - 1) / lim));
    }
    // fold of the partitions (see mvm_vec_body): done by the matmul of K tokens (the dp4a kernel, if its blocks have a warp per slice
    // and TR_KFOLD lists the token count), or else by the kernels that read its partial results (out_grp): the same sums either way
    int kfold_set[4] = { 0xFF, 0xFF, 0xFF, 0xFF };      // per matrix, bit K - 1: K-token dp4a matmuls fold in the kernel
    int mvm_nt[4] = { 0, 0, 0, 0 };                     // threads per block of the dp4a matmul for K = 1, 2, 4, 8
    int eff_fold(const Mvm& m, int K) const {
        if (K > 8 || m.fold == 1 || mma_ok(K) || !((m.kfold >> (K - 1)) & 1)) return 1;
        const int nt = mvm_nt[K <= 1 ? 0 : (K <= 2 ? 1 : (K <= 4 ? 2 : 3))];
        return nt / m.fold >= 32 ? m.fold : 1;
    }
    // partial results a matmul of K tokens leaves for the next kernel, and the runs of them that the reader sums first
    int out_parts(const Mvm& m, int K) const { const int f = eff_fold(m, K); return (eff_parts(m, K) + f - 1) / f; }
    int out_grp(const Mvm& m, int K) const { return K > 8 && !grid_decode() ? 1 : m.fold / eff_fold(m, K); }
    // logit rows evaluated for a step of K tokens (the last ones)
    static int logit_rows(int K) { return K <= (mma_ok(K) ? KLOG : 4) ? K : 1; }
    // F: fold of the narrow matmul's partitions (see mvm_vec_body); glu: wide steps form silu(gate) * up of D_FF rows (see glu_ok)
#include "tiles.hpp"
    void launch_mvm(const u32* w, float* y, int K, int G, int parts, int yrows, const ssq_t* ss, GateArgs ga = GateArgs{}, int F = 1, int glu = 0) {
        const int nq = (parts + F - 1) / F;                 // partial results written (fold F)
        if (mma_ok(K) || (grid_decode() && K > 8)) {       // one block depth per group of up to eight tokens
            const int nb = yrows / (256 * (g_mma_rt == 2 ? 2 : 1)), wg = std::min(mma_wg, (G + parts - 1) / parts);
            const size_t sm = (size_t) wg * MMA_GB * 16;
            static const int gr = getenv("TR_MMA_GR") ? std::max(1, atoi(getenv("TR_MMA_GR"))) : MMA_GR;
            ga.gy = ga.out ? ((GATE96 + gr - 1) / gr + nb - 1) / nb : 0;
            const signed char* A_ = A; const float* d8_ = d8; const int* sa_ = sa;
            // Reuse each decoded fragment for two full tiles. Keep the narrow
            // partitions, 32-element scales and total shared memory budget.
            const int tiles = tile_override();
            if (partial_grid(K)) {
                const int prefix = K % 16 <= 8 ? K / 16 * 16 : K;
                const int window = std::min(wg, mma_wg / 2);
                // Two packed windows at 31 rows. Bound the second window's
                // loads and stores to its fifteen live rows.
#define PARTIAL_GO(FIX_, WG_, S_) klaunch(true, mvm_mma_kernel<1, false, 2, FIX_, false, true, S_, (S_ != 0)>, \
                    dim3(nb, parts, (prefix + 15) / 16), dim3(256), WG_ * 2 * MMA_GB * 16, \
                    st, w, A_, d8_, sa_, y, G, parts, yrows, prefix, ss, ga, WG_, gr)
                const bool specialize = K == 31 && cc == 103 && mma_wg >= 20 && !ga.gy;
                if (specialize && G == 40 && parts == 8 && ss && yrows == 14336)
                    PARTIAL_GO(false, 5, 1);
                else if (specialize && G == 40 && parts == 8 && ss && yrows == 16384)
                    PARTIAL_GO(false, 5, 2);
                else if (specialize && G == 48 && parts == 24 && !ss && yrows == 5120)
                    PARTIAL_GO(false, 2, 3);
                else if (specialize && G == 136 && parts == 24 && !ss && yrows == 5120)
                    PARTIAL_GO(false, 6, 4);
                else if (specialize && G == 40 && parts == 4 && yrows == 34816)
                    PARTIAL_GO(true, 10, 5);
                else PARTIAL_GO(false, window, 0);
#undef PARTIAL_GO
                if (prefix < K) {
                    const size_t offset = (size_t) prefix * G;
                    klaunch(true, mvm_mma_kernel<1, false, 1, false, false, true>, dim3(nb, parts), dim3(256), sm, st, w,
                            A_ + offset * 160, d8_ + offset * 4, sa_ + offset * 4, y + (size_t) prefix * parts * yrows,
                            G, parts, yrows, K - prefix, ss ? ss + prefix : nullptr, ga, wg, gr);
                }
                ++paired_launches;
                ++packed_launches;
                return;
            }
            if (packed_grid(K)) {
                const bool fixed = mma_wg >= (K == 8 ? 10 : 20) && G == 40 && parts == 4 && yrows == 34816;
                const int window = std::min(wg, mma_wg / 2);
#define PACKED_GO(GT_, T_, FIX_, WG_, S_) klaunch(true, mvm_mma_kernel<1, GT_, T_, FIX_, false, true, S_>, \
                    dim3(nb, parts + ga.gy, K / (8 * T_)), dim3(256), T_ * WG_ * MMA_GB * 16, \
                    st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, WG_, gr)
                // A shape uses the entire partition in a single shared window.
                const bool specialize = (cc == 103 || small_test()) &&
                    (G + parts - 1) / parts <= mma_wg / (K == 8 ? 1 : 2) && (cc == 103 ? K != 16 : (K == 8 || K == 32 || K == 64 || K == 128));
                if (specialize && G == 40 && parts == 8 && ss && !ga.gy && yrows == 14336) {
                    if (K == 8) PACKED_GO(false, 1, false, 5, 1);
                    else PACKED_GO(false, 2, false, 5, 1);
                } else if (specialize && G == 40 && parts == 8 && ss && bool(ga.gy) == (K == 8) && yrows == 16384) {
                    if (K == 8) PACKED_GO(true, 1, false, 5, 2);
                    else PACKED_GO(false, 2, false, 5, 2);
                } else if (specialize && G == 48 && parts == 24 && !ss && !ga.gy && yrows == 5120) {
                    if (K == 8) PACKED_GO(false, 1, false, 2, 3);
                    else PACKED_GO(false, 2, false, 2, 3);
                } else if (specialize && G == 136 && parts == 24 && !ss && !ga.gy && yrows == 5120) {
                    if (K == 8) PACKED_GO(false, 1, false, 6, 4);
                    else PACKED_GO(false, 2, false, 6, 4);
                } else if (ga.gy) PACKED_GO(true, 1, false, wg, 0);
                else if (fixed && cc == 103 && K == 8) PACKED_GO(false, 1, true, 10, 5);
                else if (fixed && cc == 103)
                    PACKED_GO(false, 2, true, 10, 5);
                else if (fixed && K == 8) PACKED_GO(false, 1, true, 10, 0);
                else if (fixed) PACKED_GO(false, 2, true, 10, 0);
                else if (K == 8) PACKED_GO(false, 1, false, wg, 0);
                else PACKED_GO(false, 2, false, window, 0);
#undef PACKED_GO
                if (K > 8) ++paired_launches;
                ++packed_launches;
                return;
            }
            const bool paired = tiles ? tiles == 2 : cc == 103 || small_test();
            if (!tiles && (cc == 103 || small_test()) && grid_decode() && !ga.gy && g_mma_rt == 1) {
                if (G == 40 && parts == 4 && yrows == 34816) {
                    if (K == 8 && mma_wg >= 10) {
                        klaunch(true, mvm_mma_kernel<1, false, 1, true>, dim3(nb, parts), dim3(256),
                                10 * MMA_GB * 16, st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, 10, gr);
                        return;
                    }
                    if (K % 16 == 0 && mma_wg >= 20) {
                        klaunch(true, mvm_mma_kernel<1, false, 2, true>, dim3(nb, parts, K / 16), dim3(256),
                                20 * MMA_GB * 16, st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, 10, gr);
                        ++paired_launches;
                        return;
                    }
                }
                if (K % 16 != 0 && ((K >= 9 && K <= 15) || (K >= 25 && K <= 127))) {
                    // Keep an odd final tile narrow. All offsets are in live rows.
                    const int prefix = K % 16 <= 8 ? K / 16 * 16 : K;
                    const int window = std::min(wg, mma_wg / 2);
                    klaunch(true, mvm_mma_kernel<1, false, 2, false, true>, dim3(nb, parts, (prefix + 15) / 16),
                            dim3(256), (size_t) window * 2 * MMA_GB * 16, st, w, A_, d8_, sa_, y, G, parts,
                            yrows, prefix, ss, ga, window, gr);
                    if (prefix < K) {
                        const size_t offset = (size_t) prefix * G;
                        klaunch(true, mvm_mma_kernel<1, false>, dim3(nb, parts), dim3(256), sm, st, w,
                                A_ + offset * 128, d8_ + offset * 4, sa_ + offset * 4, y + (size_t) prefix * parts * yrows,
                                G, parts, yrows, K - prefix, ss ? ss + prefix : nullptr, ga, wg, gr);
                    }
                    ++paired_launches;
                    return;
                }
            }
            if (paired && (cc == 90 || cc == 103 || small_test()) && grid_decode() && K % 16 == 0 && !ga.gy && g_mma_rt == 1) {
                const int window = std::min(wg, mma_wg / 2);
                klaunch(true, mvm_mma_kernel<1, false, 2>, dim3(nb, parts, K / 16), dim3(256),
                        (size_t) window * 2 * MMA_GB * 16, st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, window, gr);
                ++paired_launches;
                return;
            }
#define MMA_GO(RT_) { if (ga.gy) klaunch(true, mvm_mma_kernel<RT_, true>, dim3(nb, parts + ga.gy), dim3(256), sm, st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, wg, gr); \
                      else klaunch(true, mvm_mma_kernel<RT_, false>, dim3(nb, parts, (K + 7) / 8), dim3(256), sm, st, w, A_, d8_, sa_, y, G, parts, yrows, K, ss, ga, wg, gr); }
            if (g_mma_rt == 2) MMA_GO(2) else MMA_GO(1)
#undef MMA_GO
            return;
        }
#ifdef MVM_ABL
        if (K <= 8) {                                    // timing ablations (wrong results): 1 no matmul, 2 loads only, 3 no fused gate rows
            if (MVM_ABL == 1) return;
            if (MVM_ABL == 2) { abl_kernel<128, 2, 1><<<dim3(yrows / 256, parts), 128, MVM_SMEM(1, G, parts), st>>>(w, A, d8, y, G, parts, yrows); return; }
            if (MVM_ABL == 3) ga = GateArgs{};
        }
#endif
        // narrow steps: 128-thread blocks of 2 consecutive rows per thread, one group requested ahead (K = 8: 4 rows, no prefetch);
        // one token on GPUs with many SMs: 256 threads of one row, which keeps more warps per SM (measured on whole decode steps).
        // Launched with programmatic dependent launch (sm_90+): the weight prologue overlaps the previous kernel's tail.
#define MVM_SMEM_SET(KERN, SM_) { static size_t set_ = 48 << 10; if ((SM_) > set_) { CK(cudaFuncSetAttribute(KERN, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) (SM_))); set_ = (SM_); } }
#define MVM_GF(KK, NT, RPT, PFD, F_) { const int nb = yrows / ((NT) / (F_) * (RPT)); ga.gy = ga.out ? (GATE96 + nb - 1) / nb : 0; \
        const signed char* A_ = A; const float* d8_ = d8; const int* sa_ = sa; const size_t sm_ = mvm_smem(KK, G, parts, F_, NT, RPT); \
        if (ga.gy) { MVM_SMEM_SET((mvm_vec_kernel<KK, NT, RPT, PFD, MVM_LP, true, F_>), sm_) klaunch(true, mvm_vec_kernel<KK, NT, RPT, PFD, MVM_LP, true, F_>, dim3(nb, nq + ga.gy), dim3(NT), sm_, st, w, A_, d8_, sa_, y, G, parts, yrows, ss, ga); } \
        else { MVM_SMEM_SET((mvm_vec_kernel<KK, NT, RPT, PFD, MVM_LP, false, F_>), sm_) klaunch(true, mvm_vec_kernel<KK, NT, RPT, PFD, MVM_LP, false, F_>, dim3(nb, nq), dim3(NT), sm_, st, w, A_, d8_, sa_, y, G, parts, yrows, ss, ga); } }
#define MVM_GO(KK, NT, RPT, PFD) { if (F == 8) MVM_GF(KK, NT, RPT, PFD, ((NT) >= 256 ? 8 : 1)) else if (F == 4) MVM_GF(KK, NT, RPT, PFD, 4) \
        else if (F == 2) MVM_GF(KK, NT, RPT, PFD, 2) else MVM_GF(KK, NT, RPT, PFD, 1) }
#define MVM_GO_(KK, ...) MVM_GO(KK, __VA_ARGS__)
#define MVM_GF_MB(KK, NT, RPT, PFD, MB, F_) { const int nb = yrows / ((NT) / (F_) * (RPT)); ga.gy = ga.out ? (GATE96 + nb - 1) / nb : 0; \
        const signed char* A_ = A; const float* d8_ = d8; const int* sa_ = sa; const size_t sm_ = mvm_smem(KK, G, parts, F_, NT, RPT); \
        if (ga.gy) { MVM_SMEM_SET((mvm_vec_kernel_mb<KK, NT, RPT, PFD, MVM_LP, true, MB, F_>), sm_) klaunch(true, mvm_vec_kernel_mb<KK, NT, RPT, PFD, MVM_LP, true, MB, F_>, dim3(nb, nq + ga.gy), dim3(NT), sm_, st, w, A_, d8_, sa_, y, G, parts, yrows, ss, ga); } \
        else { MVM_SMEM_SET((mvm_vec_kernel_mb<KK, NT, RPT, PFD, MVM_LP, false, MB, F_>), sm_) klaunch(true, mvm_vec_kernel_mb<KK, NT, RPT, PFD, MVM_LP, false, MB, F_>, dim3(nb, nq), dim3(NT), sm_, st, w, A_, d8_, sa_, y, G, parts, yrows, ss, ga); } }
#define MVM_GO_MB(KK, NT, RPT, PFD, MB) { if (F == 4) MVM_GF_MB(KK, NT, RPT, PFD, MB, 4) else if (F == 2) MVM_GF_MB(KK, NT, RPT, PFD, MB, 2) else MVM_GF_MB(KK, NT, RPT, PFD, MB, 1) }
        if (K == 1 && n_sm >= 128) MVM_GO_(1, MVM_K1_BIG)
        else if (K == 1 && cc < 80) MVM_GO_MB(1, MVM_K1_NT, MVM_K1_RPT, MVM_K1_PFD, 8)      // sm_75: 64 registers, 8 blocks per SM (-1.3%)
        else if (K == 1) MVM_GO(1, MVM_K1_NT, MVM_K1_RPT, MVM_K1_PFD)
        else if (K == 2) MVM_GO(2, MVM_K2_NT, MVM_K2_RPT, MVM_K2_PFD)
        else if (K <= 4) MVM_GO(4, MVM_K4_NT, MVM_K4_RPT, MVM_K4_PFD)
        else if (K <= 8) MVM_GO(8, MVM_K8_NT, MVM_K8_RPT, MVM_K8_PFD)
#define WIDE_GO(TF, NW) { const size_t sm_ = wide_smem((TF) * 8, WIDE_ROWS(NW), cc_major); static bool set_ = false; \
        if (!set_) { CK(cudaFuncSetAttribute(mvm_wide_kernel<TF, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_)); set_ = true; } \
        mvm_wide_kernel<TF, NW><<<dim3(glu ? glu / (WIDE_ROWS(NW) / 2) : (yrows + WIDE_ROWS(NW) - 1) / WIDE_ROWS(NW), parts, (K + TF * 8 - 1) / (TF * 8)), NW * WIDE_NWX * 32, sm_, st>>>(w, (const uint4*) A, y, G, yrows, K, ss, parts, glu); }
        else {
            int nw = 8; wide_cfg(yrows, G, &nw);
            // Keep reduction partitions, row layouts, GLU fusion and activation order fixed.
            // Only the token tile and warps per block change. KMAX=256 enables z offsets.
#if defined(TR_PAIR_PREFILL)
            if (cc == 103 && (K==128 || K==256)) {
                auto launch = [&](int code) {
                    switch(code) {
                        case 322: WIDE_GO(4, 2) break;
                        case 324: WIDE_GO(4, 4) break;
                        case 328: WIDE_GO(4, 8) break;
                        case 642: WIDE_GO(8, 2) break;
                        case 644: WIDE_GO(8, 4) break;
                        case 648: WIDE_GO(8, 8) break;
                        case 1282: WIDE_GO(16, 2) break;
                        case 1284: WIDE_GO(16, 4) break;
                        case 1288: WIDE_GO(16, 8) break;
                        default: abort();
                    }
                };
                select_wide_tile(K, G, yrows, parts, glu, ss!=nullptr, nw, y, launch);
                return;
            }
#endif
            if (nw == 4) { if (K <= 32) WIDE_GO(4, 4) else if (K <= 64) WIDE_GO(8, 4) else WIDE_GO(16, 4) }
            else { if (K <= 32) WIDE_GO(4, 8) else if (K <= 64) WIDE_GO(8, 8) else WIDE_GO(16, 8) }
        }
#undef WIDE_GO
    }
    void mvm(Mvm& m, int K, const ssq_t* ss = nullptr, GateArgs ga = GateArgs{}) { launch_mvm(m.w, ybuf, K, m.cols / 128, eff_parts(m, K), m.yrows, ss, ga, eff_fold(m, K)); }
    // wide steps: the gate / up matrix C forms silu(gate) * up itself ([K][D_FF] in ybuf) when it runs as one partition and the
    // exchange of the up rows' sums fits in its shared memory
    bool glu_ok(int K) {
        static const bool off = getenv("TR_NOGLU") != nullptr;
        int nw = 8; const int p = K > 8 ? wide_cfg(L[0].C.yrows, L[0].C.cols / 128, &nw) : 0;
        const int TF = K <= 32 ? 4 : (K <= 64 ? 8 : 16);
        return !off && K > 8 && p == 1 && cc_major >= 8 && D_FF % (WIDE_ROWS(nw) / 2) == 0 && (size_t) WIDE_ROWS(nw) / 2 * TF * 8 * 4 <= wide_smem(TF * 8, WIDE_ROWS(nw), cc_major);
    }
    // narrow steps: once the matrix just launched is done, a kernel on a side branch prefetches the first `frac` of matrix m into
    // L2 (the groups that its first wave of blocks reads first), while the small kernels between the two matrices run
    void prefetch_next(const Mvm& m, int K, double frac) {
        if (!pf_on || K > 8 || frac <= 0) return;
        const int ki = mma_ok(K) ? 4 : (K <= 1 ? 0 : (K <= 2 ? 1 : (K <= 4 ? 2 : 3)));   // 4: the tensor-core kernel
        const int F = eff_fold(m, K), nb = m.yrows / (mvm_rb[ki] / F), parts = eff_parts(m, K), G = m.cols / 128;
        const int res = mvm_res[ki] * n_sm;
        L2Pf f; f.w = (const char*) m.w; f.chunks = m.chunks; f.G = G; f.parts = parts; f.P1 = std::min(parts, F * ((res + nb - 1) / nb));
        f.j0 = mvm_pfd[ki];                          // the matmul's blocks load their first groups themselves before waiting
        const double bytes = std::min(frac * m.bytes, (double) pf_cap);
        f.nseg = std::min(f.P1 * m.chunks * ((G + parts - 1) / parts - f.j0), (int) (bytes / (7.0 * CH * 4)) + 1);
        CK(cudaEventRecord(ev_main, st)); CK(cudaStreamWaitEvent(st2, ev_main, 0));
        static const int pfb = getenv("TR_PFB") ? atoi(getenv("TR_PFB")) : 64, pft = getenv("TR_PFT") ? atoi(getenv("TR_PFT")) : 32;
        l2pf_kernel<<<pfb, pft, 0, st2>>>(f);         // many small blocks: a block's bulk prefetches are issued one after another
    }
    void lm_head(int K, const ssq_t* ss, float* y) { launch_mvm(out.w, y, K, 40, eff_parts(out, K), out.yrows, ss); }
    void addres(Mvm& m, int K, ssq_t* ss) {
#define AR_GO(G_) klaunch(K <= 8, addres_kernel<G_>, dim3((D_MODEL + 1023) / 1024, K), dim3(256), 0, st, rx, (const float*) ybuf, (int) D_MODEL, out_parts(m, K), m.yrows, 0, ss)
        GRP_SW(out_grp(m, K), AR_GO)
#undef AR_GO
    }
    // Plain batches use one in-place state per slot. Wide prep reads z directly from ybuf.
    void batch_recurrent(Layer& y, int K, const int* slots, const int* positions) {
        float* prefix = verifying_pairs ? pair_backup[&y - batch_layers.data()] : nullptr;
#define BATCH_CQ(G) batch_conv_kernel<G><<<dim3(80, K), 128, 0, st>>>(ybuf, out_parts(y.A, K), y.A.yrows, y.conv_k, y.conv[0], qkv, K <= 8 ? zsum : nullptr, K, slots, positions, prefix, verify_width)
        GRP_SW(out_grp(y.A, K), BATCH_CQ)
#undef BATCH_CQ
        batch_gdn_kernel<<<dim3(48, 16, K), 256, 0, st>>>(qkv, y.g_raw, y.dt_bias, y.ssm_a,
            y.gdn[0], gout, K, slots, positions, prefix ? prefix + prefix_capacity * 3 * QKV : nullptr, verify_width);
    }

    // narrow steps: conv + gated delta net of layer y, reading conv/gdn from copy `cur`, writing copy cur^1
    void conv_gdn(Layer& y, int K, const float* raw_in, float* rec_out, bool pdl) {
        const int ns = raw_in ? 0 : tns;                        // draft-tree leaves of this step (none in a replay)
#define CQ_GO(G_) klaunch(pdl, convqk_kernel<KT_, G_, TR_>, dim3(80), dim3(128), 0, st, (const float*) ybuf, out_parts(y.A, K), y.A.yrows, (const float*) y.conv_k, (const float*) y.conv[cur], y.conv[cur ^ 1], qkv, raw_in, rec_out, K, raw_in ? nullptr : zsum, ns)
#define CG_GO(KT, TR) { constexpr int KT_ = KT; constexpr bool TR_ = TR; GRP_SW(out_grp(y.A, K), CQ_GO) \
        klaunch(pdl, gdn_kernel<KT, TR>, dim3(48, 16), dim3(256), 0, st, (const float*) qkv, (const float*) y.g_raw, (const float*) y.dt_bias, (const float*) y.ssm_a, (const float*) y.gdn[cur], y.gdn[cur ^ 1], gout, K, ns); }
        if (ns > 0) { if (K <= 4) CG_GO(4, true) else CG_GO(8, true) }
        else if (K == 1) CG_GO(1, false) else if (K <= 4) CG_GO(4, false) else CG_GO(8, false)
#undef CG_GO
    }
    void gdn_part(int il, int K, const float* raw_in) {          // conv + gated delta net, reading conv/gdn from copy `cur`, writing copy cur^1
        Layer& y = L[il];
        conv_gdn(y, K, raw_in, (raw_in || K > KREC) ? nullptr : y.rec_conv, false);
    }

#define P(name, ...) { PROF_BEGIN(st); for (int _i = 0; _i < (g_prof ? g_rep : 1); ++_i) { __VA_ARGS__; } PROF_END(st, name); }
    // Keep the single-token split width and merge order. Configure dynamic
    // shared memory only for the selected specialization.
    template<int NB, bool Q8>
    void batch_decode(AttentionRows rows, const half* kc, const half* vc, float* part,
                      float2* ml, int K, int splits, bool setup) {
        constexpr size_t bytes = Q8 ? AD_SMEM8(1, NB) : AD_SMEM(1, NB);
        if (setup) {
            CK(cudaFuncSetAttribute(attn_dec_kernel<1, NB, Q8, false, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return;
        }
        attn_dec_kernel<1, NB, Q8, false, true><<<dim3(4, splits, K), AD_NT, bytes, st>>>(
            Q, kc, vc, ctx, 1, asp, splits, part, ml, rows, 0, 0);
    }
    template<int NB, int HB>
    void batch_scalar(AttentionRows rows, const half* kc, const half* vc, float* part,
                      float2* ml, int K, int splits, bool setup) {
        constexpr size_t bytes = AS_SMEM(NB, HB);
        if (setup) {
            CK(cudaFuncSetAttribute(attn_split_kernel<NB, HB, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return;
        }
        attn_split_kernel<NB, HB, true><<<dim3(24 / HB, splits, K), AS_NT, bytes, st>>>(
            Q, kc, vc, ctx, 1, asp, splits, part, ml, rows, 0);
    }
    template<int NB>
    void batch_splits(AttentionRows rows, const half* kc, const half* vc, float* part,
                      float2* ml, int K, int splits, bool setup) {
        auto run = as_ver == 2 ? (kv8 ? &Engine::batch_decode<NB,true> : &Engine::batch_decode<NB,false>)
                               : (as_hb == 3 ? &Engine::batch_scalar<NB,3> : &Engine::batch_scalar<NB,6>);
        (this->*run)(rows, kc, vc, part, ml, K, splits, setup);
    }
    size_t batch_attention_floats(int K, int length) const {
        return (size_t) K * 24 * ((length + asp - 1) / asp) * 258;
    }
    int batch_attn_buffers = 0;
    void batch_attention(int il, int K, const int* slots, const int* positions,
                         half* kc, half* vc, float* scratch, int max_len) {
        Layer& y = L[il];
        const AttentionRows rows{slots, positions};
        const int splits = (max_len + asp - 1) / asp;
        float2* ml = (float2*) (scratch + (size_t) K * D_INNER * splits);
        auto run = as_nb == 2 ? &Engine::batch_splits<2> : &Engine::batch_splits<1>;
        if (batch_attn_buffers != as_nb) {
            (this->*run)(rows, kc, vc, scratch, ml, K, splits, true);
            batch_attn_buffers = as_nb;
        }
        // Complete every KV write before any row reads a same-slot prefix.
#define BATCH_AP(G) attn_prep_kernel<G, true><<<dim3(32, K), 256, 0, st>>>(ybuf, out_parts(y.A, K), y.A.yrows, y.qnorm, y.knorm, Q, gate, kc, vc, ctx, 0, rope_base, 0, rows, 1 << 30, kv8)
        GRP_SW(out_grp(y.A, K), BATCH_AP)
#undef BATCH_AP
        (this->*run)(rows, kc, vc, scratch, ml, K, splits, false);
        PrepArgs a{};
        a.signs = signs[1]; a.n = D_INNER; a.G = D_INNER / 128; a.A = A; a.d8 = d8; a.sa = sa;
        a.wide = K > 8 && !grid_decode(); a.apart = scratch; a.aml = ml; a.agate = gate; a.aposd = positions; a.asp = asp; a.asmax = splits;
        if (partial_grid(K)) prep_kernel<1, true, true><<<dim3(D_INNER / 1024, K), 256, 0, st>>>(a, 4);
        else if (packed_grid(K)) prep_kernel<1, true><<<dim3(D_INNER / 1024, K), 256, 0, st>>>(a, 4);
        else prep_kernel<1><<<dim3(D_INNER / 1024, K), 256, 0, st>>>(a, 4);
    }
    // Fixed for the engine context so all widths split a position alike.
    void attn_setup() {
        attn_wide_setup();
        as_nb = cc_major >= 8 ? 2 : 1;                     // cp.async double buffering from sm_80
        kv8 = kv8_env();
        { const char* v = getenv("TR_ATTN"); as_ver = v ? atoi(v) : 2; }
        if (kv8) as_ver = 2;                               // the 8-bit cache is read by the tensor-core kernels only
        if (as_ver == 2) {                                 // tensor-core kernel: splits that fill whole waves of resident blocks
            int occ = 0;
            if (kv8) {
                CK(cudaFuncSetAttribute(attn_dec_kernel<1, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(1, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<2, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(2, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<3, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(3, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<3, 1, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(3, 1)));
                if (as_nb == 2) {
                    CK(cudaFuncSetAttribute(attn_dec_kernel<3, 2, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(3, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<1, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(1, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<2, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(2, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<3, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM8(3, 2)));
                    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_dec_kernel<3, 2, true>, AD_NT, AD_SMEM8(3, 2)));
                } else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_dec_kernel<3, 1, true>, AD_NT, AD_SMEM8(3, 1)));
            } else {
                CK(cudaFuncSetAttribute(attn_dec_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(1, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(2, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(3, 1)));
                CK(cudaFuncSetAttribute(attn_dec_kernel<3, 1, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(3, 1)));
                if (as_nb == 2) {
                    CK(cudaFuncSetAttribute(attn_dec_kernel<3, 2, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(3, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(1, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(2, 2)));
                    CK(cudaFuncSetAttribute(attn_dec_kernel<3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, AD_SMEM(3, 2)));
                }
                if (as_nb == 2) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_dec_kernel<3, 2>, AD_NT, AD_SMEM(3, 2)));
                else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_dec_kernel<3, 1>, AD_NT, AD_SMEM(3, 1)));
            }
            const int slots = std::max(1, occ) * n_sm;
            int S = 64; double best = 0;
            for (int c = 24; c <= 64; ++c) { const int w = (4 * c + slots - 1) / slots; const double eff = 4.0 * c / ((double) w * slots); if (eff > best + 1e-9) { best = eff; S = c; } }
            if (const char* v = getenv("TR_ASPLITS")) S = atoi(v);
            asp = AD_CP * ((ctx + S * AD_CP - 1) / (S * AD_CP)); asmax = (ctx + asp - 1) / asp;
            CK(Pool::raw((void**) &aml, (size_t) 8 * 24 * asmax * sizeof(float2)));
            return;
        }
        asp = AS_CP * ((ctx + 64 * AS_CP - 1) / (64 * AS_CP)); asmax = (ctx + asp - 1) / asp;     // at most 64 splits
        as_hb = ctx <= 8192 ? 3 : 6;                       // query heads per block: more blocks at short contexts, less L2 traffic at long ones
        if (as_nb == 2) {
            CK(cudaFuncSetAttribute(attn_split_kernel<2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, AS_SMEM(2, 3)));
            CK(cudaFuncSetAttribute(attn_split_kernel<2, 6>, cudaFuncAttributeMaxDynamicSharedMemorySize, AS_SMEM(2, 6)));
        } else {
            CK(cudaFuncSetAttribute(attn_split_kernel<1, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, AS_SMEM(1, 3)));
            CK(cudaFuncSetAttribute(attn_split_kernel<1, 6>, cudaFuncAttributeMaxDynamicSharedMemorySize, AS_SMEM(1, 6)));
        }
        CK(Pool::raw((void**) &aml, (size_t) 8 * 24 * asmax * sizeof(float2)));
    }
    size_t attn_part_floats() const { return (size_t) 8 * 24 * asmax * 256; }
    void attn_free() { CK((cudaFree)(aml)); aml = nullptr; }      // (aml is a separate allocation)
    std::string attn_desc() const { char b[160]; snprintf(b, sizeof b, "v%d SP %d x %d NB %d HB %d%s", as_ver, asp, asmax, as_nb, as_hb, kv8 ? " KV8" : ""); return b; }
    // narrow-step attention of layer y: split partials into ybuf (free between attn_prep and mvmB), then prep mode 4 combines them
    void attn_split(const half* kc, const half* vc, int K, const int* posd, int pos, bool pdl, const float* q_ = nullptr, float* part_ = nullptr, float2* ml_ = nullptr, int pstart = 0) {
        if (!q_) { q_ = Q; part_ = ybuf; ml_ = aml; }
        if (as_ver == 2) {
#define AD_GO(NTP, NB) { if (kv8) klaunch(pdl, attn_dec_kernel<NTP, NB, true>, dim3(4, asmax), dim3(AD_NT), (size_t) AD_SMEM8(NTP, NB), st, q_, kc, vc, ctx, K, asp, asmax, part_, ml_, posd, pos, pstart, 1 << 30); \
            else klaunch(pdl, attn_dec_kernel<NTP, NB>, dim3(4, asmax), dim3(AD_NT), (size_t) AD_SMEM(NTP, NB), st, q_, kc, vc, ctx, K, asp, asmax, part_, ml_, posd, pos, pstart, 1 << 30); }
#define AD_GT(NB) { if (kv8) klaunch(pdl, attn_dec_kernel<3, NB, true, true>, dim3(4, asmax), dim3(AD_NT), (size_t) AD_SMEM8(3, NB), st, q_, kc, vc, ctx, K, asp, asmax, part_, ml_, posd, pos, pstart, K - tns); \
            else klaunch(pdl, attn_dec_kernel<3, NB, false, true>, dim3(4, asmax), dim3(AD_NT), (size_t) AD_SMEM(3, NB), st, q_, kc, vc, ctx, K, asp, asmax, part_, ml_, posd, pos, pstart, K - tns); }
            if (q_ == Q && tns) { if (as_nb == 2) AD_GT(2) else AD_GT(1) }       // draft-tree step (K >= 3)
            else if (as_nb == 2) { if (K == 1) AD_GO(1, 2) else if (K == 2) AD_GO(2, 2) else AD_GO(3, 2) }
            else { if (K == 1) AD_GO(1, 1) else if (K == 2) AD_GO(2, 1) else AD_GO(3, 1) }
#undef AD_GT
#undef AD_GO
            return;
        }
#define AS_GO(NB, HB) klaunch(pdl, attn_split_kernel<NB, HB>, dim3(4 * 6 / (HB), asmax), dim3(AS_NT), (size_t) AS_SMEM(NB, HB), st, q_, kc, vc, ctx, K, asp, asmax, part_, ml_, posd, pos)
        if (as_nb == 2) { if (as_hb == 3) AS_GO(2, 3); else AS_GO(2, 6); }
        else { if (as_hb == 3) AS_GO(1, 3); else AS_GO(1, 6); }
#undef AS_GO
    }
    void prep_attn(int K, bool pdl) {
        PrepArgs a{}; a.signs = signs[1]; a.n = D_INNER; a.G = D_INNER / 128; a.A = A; a.d8 = d8; a.sa = sa;
        a.apart = ybuf; a.aml = aml; a.agate = gate; a.aposd = d_pos; a.asp = asp; a.asmax = asmax; a.ak = K;
        klaunch(pdl, prep_kernel<1>, dim3(D_INNER / 1024, K), dim3(256), 0, st, a, 4);
    }
    // wide steps: GQA-packed attention, split over the positions so that the blocks fill whole waves (partials in ybuf, free here)
    template<bool Pair = false>
    void attn_wide2(const float* q_, const float* g_, const half* kc, const half* vc, int pos, float* o_, int K, int2 ids = {}) {
        const int width = Pair ? 128 : K; // split as a single prompt to preserve rounding
        const int hpb = aw2_hpb, blocks0 = 4 * (6 / hpb) * ((width + 15) / 16), slots = std::max(1, aw2_occ) * n_sm, Lmax = pos + width;
        int S = 1; double best = 0;
        const int smax = std::max(1, std::min(aw2_smax, (Lmax + 4 * AW2_CP - 1) / (4 * AW2_CP)));
        for (int c = 1; c <= smax; ++c) { const int w = (blocks0 * c + slots - 1) / slots; const double eff = (double) blocks0 * c / ((double) w * slots); if (eff > best + 0.02) { best = eff; S = c; } }
        if (aw2_splits > 0) S = std::min(aw2_splits, smax);
        const int SPW = AW2_CP * ((Lmax + S * AW2_CP - 1) / (S * AW2_CP)); S = (Lmax + SPW - 1) / SPW;
        float* part = ybuf; float2* pml = (float2*) (ybuf + (size_t) K * 24 * S * 256);
        const dim3 grid(4 * (6 / hpb), (K + 15) / 16, S);
        if (kv8) {
            if (hpb == 6) attn_wide2_kernel<6, true, Pair><<<grid, 6 * 32, aw2_smem(6), st>>>(q_, g_, kc, vc, ctx, pos, o_, K, SPW, part, pml, ids);
            else attn_wide2_kernel<3, true, Pair><<<grid, 3 * 32, aw2_smem(3), st>>>(q_, g_, kc, vc, ctx, pos, o_, K, SPW, part, pml, ids);
        } else if (hpb == 6) attn_wide2_kernel<6, false, Pair><<<grid, 6 * 32, AW2_SMEM(6), st>>>(q_, g_, kc, vc, ctx, pos, o_, K, SPW, part, pml, ids);
        else attn_wide2_kernel<3, false, Pair><<<grid, 3 * 32, AW2_SMEM(3), st>>>(q_, g_, kc, vc, ctx, pos, o_, K, SPW, part, pml, ids);
        if (S > 1) attn_wide_combine<<<dim3(24, K), 256, 0, st>>>(part, pml, g_, o_, pos, K, SPW, S, Pair);
    }
    size_t aw2_smem(int hpb) const { return kv8 ? AW2_SMEM8(hpb, cc_major >= 8) : AW2_SMEM(hpb); }
    void attn_wide_setup() {
        { const char* v = getenv("TR_WATTN"); aw2_ver = v ? atoi(v) : 2; }
        { const char* v = getenv("TR_WSPLITS"); aw2_splits = v ? atoi(v) : 0; }
        kv8 = kv8_env();
        if (kv8) {                                         // the 8-bit cache is read by attn_wide2_kernel only
            aw2_ver = 2;
            aw2_hpb = (cc_major >= 8 && aw2_smem(6) <= 99 * 1024) ? 6 : 3;
            if (const char* v = getenv("TR_WHPB")) aw2_hpb = atoi(v) == 3 ? 3 : 6;
            if (aw2_hpb == 6) CK(cudaFuncSetAttribute(attn_wide2_kernel<6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, aw2_smem(6)));
            CK(cudaFuncSetAttribute(attn_wide2_kernel<3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, aw2_smem(3)));
            if (aw2_hpb == 6) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&aw2_occ, attn_wide2_kernel<6, true>, 6 * 32, aw2_smem(6)));
            else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&aw2_occ, attn_wide2_kernel<3, true>, 3 * 32, aw2_smem(3)));
            return;
        }
        aw2_hpb = (cc_major >= 8 && AW2_SMEM(6) <= 99 * 1024) ? 6 : 3;
        if (const char* v = getenv("TR_WHPB")) aw2_hpb = atoi(v) == 3 ? 3 : 6;
        if (aw2_hpb == 6) CK(cudaFuncSetAttribute(attn_wide2_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, AW2_SMEM(6)));
        CK(cudaFuncSetAttribute(attn_wide2_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, AW2_SMEM(3)));
        if (aw2_hpb == 6) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&aw2_occ, attn_wide2_kernel<6>, 6 * 32, AW2_SMEM(6)));
        else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&aw2_occ, attn_wide2_kernel<3>, 3 * 32, AW2_SMEM(3)));
    }
    void attn(const float* q_, const float* g_, const half* kc, const half* vc, int pos, float* o_, int K, int pstart, const int* posd = nullptr, bool pdl = false) {
        if (K == 1 && pstart && as_ver == 2 && mtp_part) {                  // MTP head: split over the context like the trunk's narrow steps
            attn_split(kc, vc, 1, posd, pos, pdl, q_, mtp_part, mtp_ml, pstart);
            attn_split_combine<<<24, 256, 0, st>>>(mtp_part, mtp_ml, g_, o_, posd, pos, asp, asmax);
        } else if (kv8 && (K <= 8 || pstart)) { fprintf(stderr, "tritrun: TR_KV8 attention path not supported (K %d, pstart %d)\n", K, pstart); abort(); }
        else if (K == 1) klaunch(pdl, attn_kernel<1>, dim3(24, 1), dim3(256), 0, st, q_, g_, kc, vc, ctx, pos, o_, K, pstart, posd);
        else if (K <= 4) klaunch(pdl, attn_kernel<4>, dim3(24, 1), dim3(256), 0, st, q_, g_, kc, vc, ctx, pos, o_, K, pstart, posd);
        else if (K <= 8 || pstart) klaunch(pdl, attn_kernel<8>, dim3(24, (K + 7) / 8), dim3(256), 0, st, q_, g_, kc, vc, ctx, pos, o_, K, pstart, posd);
        else if (aw2_ver == 2) attn_wide2(q_, g_, kc, vc, pos, o_, K);
        else attn_wide_kernel<<<dim3(24, (K + AW_T - 1) / AW_T), 128, 0, st>>>(q_, g_, kc, vc, ctx, pos, o_, K);
    }
#include "batch.hpp"
#include "batch_mtp.hpp"
#include "pair.hpp"
    void layer(int il, int K, int pos) {
        Layer& y = L[il];
        ssq_t* sA = slot(2 * il); ssq_t* sP = slot(2 * il + 1);
        P("prep_norm", prep_norm(il ? &L[il - 1].D : nullptr, y.attn_norm, K, sA));
        GateArgs ga{};
        const bool gfuse = y.recr && (K <= 2 || mma_ok(K));    // dp4a steps of 4 or 8: extra blocks cost more than a launch of their own

        if (gfuse) { ga.x = rx; ga.nw = y.attn_norm; ga.wb = y.wb; ga.wa = y.wa; ga.out = y.g_raw; }
        P("mvmA", mvm(y.A, K, sA, ga));
        prefetch_next(y.B, K, pf_frac[1]);
        if (y.recr) {
            if (K > 8) {                                        // wide steps: kernels that work across tokens (never rolled back)
                if (grid_decode()) P("gate", (gate_kernel<<<dim3(96, (K + 7) / 8), 256, 0, st>>>(rx, sA, y.attn_norm, y.wb, y.wa, y.g_raw, K)))
                else P("gate", (gate_mma_kernel<GATE_NWG, GATE_MT><<<dim3((K + 7) / 8, 6 / GATE_MT), GATE_NWG * 32, 0, st>>>(rx, sA, y.attn_norm, y.wb, y.wa, y.g_raw, K)));
                if (pair_slots[0] >= 0) pair_recurrent(batch_layers[il], pos);
                else if (batch_max_len) P("batch_recurrent", batch_recurrent(batch_layers[il], K, batch_slots, batch_pos))
                else {
                    P("conv", (convqk_wide_kernel<16><<<dim3(80, (K + 15) / 16), 128, 0, st>>>(ybuf, eff_parts(y.A, K), y.A.yrows, y.conv_k, y.conv[cur], y.conv[cur ^ 1], qkv, K)));
                    P("gdn", (gdn_wide_kernel<GDN_TT, GDN_NTH><<<dim3(48, 128 / (GDN_NTH / GDN_L * GDN_CPT)), GDN_NTH, 0, st>>>(qkv, y.g_raw, y.dt_bias, y.ssm_a, y.gdn[cur], y.gdn[cur ^ 1], gout, K)));
                }
            } else {
                if (!gfuse) P("gate", klaunch(true, gate_kernel, dim3(96, (K + 7) / 8), dim3(256), 0, st, (const float*) rx, (const ssq_t*) sA, (const float*) y.attn_norm, (const half*) y.wb, (const half*) y.wa, y.g_raw, K));
                if (batch_max_len) P("batch_recurrent", batch_recurrent(batch_layers[il], K, batch_slots, batch_pos))
                else P("conv+gdn", conv_gdn(y, K, nullptr, K > KREC ? nullptr : y.rec_conv, true));
            }
            if (K <= 8) P("prep_ssm", prep(2, gout, D_INNER, D_INNER, 1, QKV + D_INNER, signs[1], y.ssm_norm, 0, zsum, K))   // z summed by conv
            else P("prep_ssm", prep(2, gout, D_INNER, D_INNER, eff_parts(y.A, K), y.A.yrows, signs[1], y.ssm_norm, 0, ybuf, K, nullptr, out_grp(y.A, K)));
        } else if (pair_slots[0] >= 0) {
            pair_attention(batch_layers[il], pos);
            prep(3, attn_out, D_INNER, D_INNER, 0, 0, signs[1], nullptr, 0, nullptr, K);
        } else if (batch_max_len) {
            auto& b = batch_layers[il];
            P("batch_attention", batch_attention(il, K, batch_slots, batch_pos, b.kc, b.vc, batch_scratch, batch_max_len));
        } else {
#define AP_GO(G_) klaunch(K <= 8, attn_prep_kernel<G_>, dim3(32, K), dim3(256), 0, st, (const float*) ybuf, out_parts(y.A, K), y.A.yrows, (const float*) y.qnorm, (const float*) y.knorm, Q, gate, y.kc, y.vc, ctx, pos, rope_base, 0, (const int*) d_pos, tns ? K - tns : 1 << 30, (int) kv8)
            P("attn_prep", GRP_SW(out_grp(y.A, K), AP_GO));
#undef AP_GO
            if (K <= 8) {
                P("attn", attn_split(y.kc, y.vc, K, d_pos, pos, true));
                P("prep_wo", prep_attn(K, true));
            } else {
                P("attn", attn(Q, gate, y.kc, y.vc, pos, attn_out, K, 0, d_pos));
                P("prep_wo", prep(3, attn_out, D_INNER, D_INNER, 0, 0, signs[1], nullptr, 0, nullptr, K));
            }
        }
        P("mvmB", mvm(y.B, K));
        prefetch_next(y.C, K, pf_frac[2]);
        P("prep_norm", prep_norm(&y.B, y.post_norm, K, sP));
        const bool glu = !grid_decode() && glu_ok(K);
        P("mvmC", glu ? launch_mvm(y.C.w, ybuf, K, y.C.cols / 128, 1, y.C.yrows, sP, GateArgs{}, 1, D_FF) : mvm(y.C, K, sP));
        prefetch_next(y.D, K, pf_frac[3]);
        P("prep_swiglu", prep(1, nullptr, D_FF, D_FF, out_parts(y.C, K), y.C.yrows, signs[2], nullptr, glu ? -1 : D_FF, ybuf, K, nullptr, out_grp(y.C, K)));
        P("mvmD", mvm(y.D, K));
        if (il + 1 < 64) prefetch_next(L[il + 1].A, K, pf_frac[0]);
    }

    // runs K tokens at positions pos..; fills hlast, and logits_host if want_logits.  State written into copy cur^1 (not committed)
    // Steps of up to 8 tokens run as CUDA graphs: one per (K, state copy cur, logits mode), captured on first use.  Every pointer in a
    // step is fixed and the position is read from d_pos, so a graph replays exactly the launches of step_body.  TR_NOGRAPH=1 disables.
    std::map<int, cudaGraphExec_t> graphs;
    const bool use_graphs = getenv("TR_NOGRAPH") == nullptr;
    void step(const int* toks, int K, int pos, int want_logits) {
        if (K > kmax) { fprintf(stderr, "step of %d tokens: wider than this engine's %d (TR_LOWVRAM)\n", K, kmax); abort(); }
        kv_ensure(pos + K + kv_lead);                           // with room for the MTP rows that follow (drafts reach pos + K + 7)
        if (toks) embed_upload(toks, K, pos);                   // null: token rows and position are on the device already (GPU drafts)
        if (K > 8 || g_prof || !use_graphs) { step_body(K, pos, want_logits); return; }
        const int key = (K * 2 + cur) * 4 + want_logits + 100 * tns;
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            const auto c0 = std::chrono::steady_clock::now();
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            step_body(K, pos, want_logits);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g));
            it = graphs.emplace(key, ex).first;
            cap_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count(); ++cap_n;
        }
        if (!cap_only) CK(cudaGraphLaunch(it->second, st));
    }
    void step_body(int K, int pos, int want_logits, bool force_length = false) {
        // the memsets come first, so that every later kernel of the step follows a kernel (programmatic dependent launch)
        CK(cudaMemsetAsync(ssq, 0, (size_t) (2 * 64 + 2) * KMAX * sizeof(ssq_t), st));
        if (want_logits == 2) CK(cudaMemsetAsync(am, 0, (size_t) KMAX * sizeof(ssq_t), st));
        embed_kernel<<<dim3(5, K), 256, 0, st>>>(tok_rows, signs[0], rx);
        for (int il = 0; il < 64; ++il) layer(il, K, pos);
        addres(L[63].D, K, slot(128));
        klaunch(K <= 8, norm_store_kernel, dim3((D_MODEL + 255) / 256, K), dim3(256), 0, st, (const float*) rx, (const ssq_t*) slot(128), (const float*) out_norm, hlast, (int) D_MODEL, (int) D_MODEL);
        if (want_logits) {
            const int Kl = logit_rows(K), L0 = K - Kl;              // wide (prefill) steps only need the last token's logits
            prep(0, rx + (size_t) L0 * D_MODEL, D_MODEL, D_MODEL, 0, 0, signs[0], out_norm, 0, nullptr, Kl);
            lm_head(Kl, slot(128) + L0, y_logits);
            if (want_logits == 2) {
                if (force_length) mask_bonsai_eog<<<1, 5*KLOG, 0, st>>>(y_logits, out.yrows, 1u << (Kl-1));
                klaunch(!force_length, argmax_kernel, dim3(128, Kl), dim3(256), 0, st, (const float*) y_logits, out.yrows, n_vocab, am);
                CK(cudaMemcpyAsync(am_host, am, (size_t) Kl * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
            }
            else {                                                  // 1: tr_eval (up to KHOST rows, else the last one); 3: every row
                const int c0 = want_logits == 3 || Kl <= KHOST ? 0 : Kl - 1;
                for (int k = c0; k < Kl; ++k) CK(cudaMemcpyAsync(logits_host + (size_t) (k - c0) * n_vocab, y_logits + (size_t) k * out.yrows, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost, st));
            }
        }
        if (pf_on && K <= 8) { CK(cudaEventRecord(ev_side, st2)); CK(cudaStreamWaitEvent(st, ev_side, 0)); }   // join the prefetch branch
    }
    void sync() { CK(cudaStreamSynchronize(st)); }
    // GPU argmax of K logit rows; result rows in am_host after sync()
    void argmax_gpu(const float* y, int K, int yrows) {
        CK(cudaMemsetAsync(am, 0, (size_t) KMAX * sizeof(ssq_t), st));
        argmax_kernel<<<dim3(128, K), 256, 0, st>>>(y, yrows, n_vocab, am);
        CK(cudaMemcpyAsync(am_host, am, (size_t) K * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
    }
    static int argmax_tok(ssq_t key) { return (int) (u32) ~(u32) (key & 0xFFFFFFFFu); }
    // after step(): keep only the first `kept` of K tokens.  Full acceptance = swap; otherwise replay the recorded inputs.
    // tree steps (tns leaves): K is the chain's rows; leaf: the accepted leaf's row (its depth is kept - 1), -1 for none
    int tns = 0;                                     // draft-tree leaves of the next step (the last tns rows)
    TreeGather tg{};
    void commit(int K, int kept, int leaf = -1, int pos = 0) {
        if (leaf >= 0) {
            tree_gather_kernel<<<66, 256, 0, st>>>(tg, ctx, pos, leaf, kept - 1, (uint4*) tok_rows, hlast, (int) kv8);
            K = kept + 1;                                       // replay the kept rows
        }
        if (kept < K) {
            auto body = [&] { for (int il = 0; il < 64; ++il) if (L[il].recr) gdn_part(il, kept, L[il].rec_conv); };
            if (g_prof || !use_graphs || kept > KREC) body();
            else {                                              // replay as a graph: one per (kept, state copy)
                const int key = kept * 2 + cur;
                auto it = rgraphs.find(key);
                if (it == rgraphs.end()) {
                    const auto c0 = std::chrono::steady_clock::now();
                    cudaGraph_t g; cudaGraphExec_t ex;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); body(); CK(cudaStreamEndCapture(st, &g));
                    CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g));
                    it = rgraphs.emplace(key, ex).first;
                    cap_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count(); ++cap_n;
                }
                if (cap_only) return;
                CK(cudaGraphLaunch(it->second, st));
            }
        }
        cur ^= 1;
    }
    void reset_state() {
        cur = 0;
        for (auto& y : L) if (y.recr) { CK(cudaMemset(y.conv[0], 0, (size_t) 3 * QKV * 4)); CK(cudaMemset(y.gdn[0], 0, (size_t) 48 * 128 * 128 * 4)); }
    }
    // API used by tests: evaluate K tokens, full commit
    void eval(const float* embeds, int K, int pos, float* logits_out) {
        (void) embeds; (void) K; (void) pos; (void) logits_out;
    }

    // -------- MTP head: one row (input token embedding + trunk hidden h), position = the input token's position
    // draft=false: only fill K/V (catch-up rows); returns argmax token of the draft logits when draft=true and leaves h_next in mtp.h_next
    void norm(const float* a, const float* b, float* sum_out, const float* w, float* dst, int stride, int K, ssq_t* slot_ = nullptr) {
        norm_kernel<<<K, 512, 0, st>>>(a, b, sum_out, w, dst, slot_, D_MODEL, stride);
    }
    void q4mv(const Q4& m, const float* x, float* y, int ystride = 0, int K = 1, int r0 = 0, int nr = 0) {
        if (!nr) nr = m.rows; if (!ystride) ystride = nr;
        if (K == 1) q4mv_kernel<1><<<(nr + 63) / 64, 512, 0, st>>>(m.nib, m.sc, x, y, m.rows, r0, m.nblk, ystride, 1);
        else q4mv_kernel<4><<<dim3((nr + 63) / 64, (K + 3) / 4), 512, 0, st>>>(m.nib, m.sc, x, y, m.rows, r0, m.nblk, ystride, K);
    }
    // MTP K/V rows for K consecutive tokens: (embedding of toks[k], h[k]) at positions pos..pos+K-1.  Uses trunk scratch, no extra VRAM
    void mtp_catchup(const float* h, const int* toks, int K, int pos, const unsigned char* rows = nullptr) {
        if (K <= 0) return;
        kv_ensure(pos + K);
        Mtp& m = mtp;
        float* be = rx; float* cat = qkv; float* y0 = gout; float* yn = gated; float* ykv = Q;
        if (rows) embed_kernel<<<dim3(5, K), 256, 0, st>>>(rows, signs[0], be);     // rows already on the device (GPU drafts)
        else embed_gpu(toks, K, be);
        norm(be, nullptr, nullptr, m.enorm, cat, 2 * D_MODEL, K);
        norm(h, nullptr, nullptr, m.hnorm, cat + D_MODEL, 2 * D_MODEL, K);
        q4mv(m.eh, cat, y0, D_MODEL, K);
        norm(y0, nullptr, nullptr, m.attn_norm, yn, D_MODEL, K);
        q4mv(m.qkv, yn, ykv, 2048, K, 12288, 2048);
        attn_prep_kernel<1><<<dim3(8, K), 256, 0, st>>>(ykv - 12288, 1, 2048, m.qnorm, m.knorm, m.Q, m.gateb, m.kc, m.vc, ctx, pos, rope_base, 24, nullptr, 1 << 30, (int) kv8);
    }
    int mtp_row(const float* h, int tok, int pos, bool draft) {
        Mtp& m = mtp;
        kv_ensure(pos + 1);
        embed_gpu(&tok, 1, m.b_e);
        P("m_norm", norm(m.b_e, nullptr, nullptr, m.enorm, m.b_cat, D_MODEL, 1));
        P("m_norm", norm(h, nullptr, nullptr, m.hnorm, m.b_cat + D_MODEL, D_MODEL, 1));
        P("m_q4_eh", q4mv(m.eh, m.b_cat, m.y0));
        P("m_norm", norm(m.y0, nullptr, nullptr, m.attn_norm, m.yn, D_MODEL, 1));
        P("m_q4_qkv", q4mv(m.qkv, m.yn, m.yq));                 // q [0, 12288) | k | v
        attn_prep_kernel<1><<<dim3(32, 1), 256, 0, st>>>(m.yq, 1, 14336, m.qnorm, m.knorm, m.Q, m.gateb, m.kc, m.vc, ctx, pos, rope_base, 0, nullptr, 1 << 30, (int) kv8);
        if (!draft) return 0;
        P("m_attn", attn(m.Q, m.gateb, m.kc, m.vc, pos, m.attn_out, 1, 1));
        P("m_q4_wo", q4mv(m.wo, m.attn_out, m.wo_out));
        P("m_norm", norm(m.y0, m.wo_out, m.y1, m.post_norm, m.pn, D_MODEL, 1));
        P("m_q4_ffn", q4mv(m.gu, m.pn, m.fg));
        P("m_swiglu", (swiglu_kernel<<<(D_FF + 255) / 256, 256, 0, st>>>(m.fg, m.fu, m.fs, D_FF)));
        P("m_q4_down", q4mv(m.down, m.fs, m.y2));
        P("m_norm", norm(m.y1, m.y2, m.y2, m.head_norm, m.h_next, D_MODEL, 1, m.slots + 4));
        prep(0, m.y2, D_MODEL, D_MODEL, 0, 0, signs[0], m.head_norm, 0, nullptr, 1);
        P("m_head", lm_head(1, m.slots + 4, m.y_logits));
        P("m_argmax", argmax_gpu(m.y_logits, 1, out.yrows));
        sync();
        return argmax_tok(am_host[0]);
    }
    // a round starts: token row 0 and the step position (embed_upload), and the MTP positions pos .. pos + D - 1 of the draft rows
    void round_upload(int cur_tok, int pos, int D) {
        kv_ensure(pos + D + 1);
        embed_upload(&cur_tok, 1, pos);
        for (int d = 0; d < D; ++d) h_tok[64 + d] = pos + d;
        CK(cudaMemcpyAsync(d_mpos, h_tok + 64, D * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    // draft row d of a round: input token row tok_rows[d], hidden h; output: draft id in d_tok[d + 1], its row in tok_rows[d + 1], h_next
    int dsib = 0, dleaf0 = 0;                        // draft chain: rows d < dsib also pick their runner-up, into token row dleaf0 + d
    void mtp_draft_row(const float* h, int d) {
        Mtp& m = mtp;
        P("d_embed", (embed_kernel<<<dim3(5, 1), 256, 0, st>>>(tok_rows + (size_t) d * 1120, signs[0], m.b_e)));
        P("d_norm", norm(m.b_e, nullptr, nullptr, m.enorm, m.b_cat, D_MODEL, 1));
        P("d_norm", norm(h, nullptr, nullptr, m.hnorm, m.b_cat + D_MODEL, D_MODEL, 1));
        P("d_q4_eh", q4mv(m.eh, m.b_cat, m.y0));
        P("d_norm", norm(m.y0, nullptr, nullptr, m.attn_norm, m.yn, D_MODEL, 1));
        P("d_q4_qkv", q4mv(m.qkv, m.yn, m.yq));
        P("d_attn_prep", (attn_prep_kernel<1><<<dim3(32, 1), 256, 0, st>>>(m.yq, 1, 14336, m.qnorm, m.knorm, m.Q, m.gateb, m.kc, m.vc, ctx, 0, rope_base, 0, d_mpos + d, 1 << 30, (int) kv8)));
        P("d_attn", attn(m.Q, m.gateb, m.kc, m.vc, 0, m.attn_out, 1, 1, d_mpos + d));
        P("d_q4_wo", q4mv(m.wo, m.attn_out, m.wo_out));
        P("d_norm", norm(m.y0, m.wo_out, m.y1, m.post_norm, m.pn, D_MODEL, 1));
        P("d_q4_ffn", q4mv(m.gu, m.pn, m.fg));
        P("d_swiglu", (swiglu_kernel<<<(D_FF + 255) / 256, 256, 0, st>>>(m.fg, m.fu, m.fs, D_FF)));
        P("d_q4_down", q4mv(m.down, m.fs, m.y2));
        P("d_norm", norm(m.y1, m.y2, m.y2, m.head_norm, m.h_next, D_MODEL, 1, m.slots + 4));
        P("d_prep", prep(0, m.y2, D_MODEL, D_MODEL, 0, 0, signs[0], m.head_norm, 0, nullptr, 1));
        P("d_head", launch_mvm(out.w, m.y_logits, 1, 40, draft_parts, draft_yrows, m.slots + 4));
        P("d_argmax", (argmax_parts_kernel<<<std::min(64, draft_yrows / 256), 256, 0, st>>>(m.y_logits, draft_parts, draft_yrows, nv_draft, am_d)));
        if (d < dsib) argmax2_parts_kernel<<<std::min(64, draft_yrows / 256), 256, 0, st>>>(m.y_logits, draft_parts, draft_yrows, nv_draft, am_d);
        if (rank_on) sum_parts_kernel<<<64, 256, 0, st>>>(m.y_logits, draft_parts, draft_yrows, nv_draft, rank_buf + (size_t) d * draft_yrows);
        P("d_pick", (draft_pick_kernel<<<1, 96, 0, st>>>(am_d, (const uint4*) tok_table, (const uint4*) tok_htable_d, draft_ndev, (uint4*) tok_rows, d_tok, d, nv_draft)));
        if (d < dsib) draft_pick_kernel<<<1, 96, 0, st>>>(am_d + 1, (const uint4*) tok_table, (const uint4*) tok_htable_d, draft_ndev, (uint4*) tok_rows, d_tok, dleaf0 + d - 1, nv_draft);
    }
    // D draft rows from (tok_rows[0], h_last); the draft ids end in h_tok[0 .. D - 1] (after a sync).  One CUDA graph per (D, S).
    // S: the runner-ups of the first S rows too (draft-tree leaves of depths 1 .. S), token rows and ids at 1 + D .. D + S
    void draft_chain(int D, int S = 0) {
        auto body = [&] {
            dsib = S; dleaf0 = 1 + D;
            for (int d = 0; d < D; ++d) mtp_draft_row(d == 0 ? h_last : mtp.h_next, d);
            dsib = 0;
            CK(cudaMemcpyAsync(h_tok, d_tok + 1, (D + S) * sizeof(int), cudaMemcpyDeviceToHost, st));
        };
        if (g_prof || !use_graphs) { body(); return; }
        auto it = dgraphs.find(D + 16 * S);
        if (it == dgraphs.end()) {
            const auto c0 = std::chrono::steady_clock::now();
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); body(); CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphDestroy(g));
            it = dgraphs.emplace(D + 16 * S, ex).first;
            cap_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count(); ++cap_n;
        }
        if (!cap_only) CK(cudaGraphLaunch(it->second, st));
    }
    // CUDA graphs of the decode steps, rollback replays and draft chains captured at load (TR_NOPREWARM=1: on first use, as before), so
    // that neither the first tokens of a process nor a draft count or leaf count tried first in a round pay for a capture.  Only
    // captured here, never launched.  leaves: graphs of tree steps with up to that many leaves too
    bool cap_only = false;
    // draft-tree leaves allowed per round (TR_SPEC_SIB): 1 from sm_80; none on sm_75, where steps wide enough for a leaf next to three
    // drafts switch to the emulated tensor-core kernel and cost more than the leaf gains
    int spec_leaves() const { const char* v = getenv("TR_SPEC_SIB"); return std::max(0, v ? atoi(v) : (cc >= 80 ? 1 : 0)); }
    void prewarm(bool spec, int leaves) {
        if (!use_graphs || g_prof || getenv("TR_NOPREWARM")) return;
        tok_alloc(); sync();                        // (graphs bake the token rows' address in)
        const int c0 = cur; cap_only = true;
        for (int c = 0; c < 2; ++c) {
            cur = c;
            for (int K = 1; K <= (spec ? 8 : 1); ++K) step(nullptr, K, 0, 2);
            if (!spec) continue;
            for (int kept = 1; kept < KREC; ++kept) commit(KREC, kept);
            for (int ns = 1; ns <= leaves; ++ns)
                for (int K = 2 * ns + 1; K <= KREC; ++K) if (logit_rows(K) == K) { tns = ns; step(nullptr, K, 0, 2); tns = 0; }
        }
        if (spec && nv_draft > 0) for (int D = 1; D < KREC; ++D) for (int S = 0; S <= std::min(D, leaves); ++S) if (1 + D + S <= KREC) draft_chain(D, S);
        cap_only = false; cur = c0;
    }
    int argmax(const float* l) const { int b = 0; float bv = l[0]; for (int i = 1; i < n_vocab; ++i) if (l[i] > bv) { bv = l[i]; b = i; } return b; }
};

__global__ void nop_kernel(float* x) { if (blockIdx.x > 1000000) x[0] = 1; }
extern "C" {
// cost of launches alone: n empty kernels back to back (microseconds per launch: enqueue only, and including execution)
void tr_launch_cost(void* p, int n, int blocks, double* out) {
    Engine* e = (Engine*) p; CK(cudaStreamSynchronize(e->st));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) nop_kernel<<<blocks, 256, 0, e->st>>>(e->rx);
    const auto t1 = std::chrono::steady_clock::now();
    CK(cudaStreamSynchronize(e->st));
    const auto t2 = std::chrono::steady_clock::now();
    out[0] = std::chrono::duration<double>(t1 - t0).count() / n * 1e6; out[1] = std::chrono::duration<double>(t2 - t0).count() / n * 1e6;
}
// read-only bandwidth: the whole weight arena in one kernel, and split like the engine's matmuls (n kernels of 1/n each); GB/s
__global__ void read_kernel(const uint4* w, size_t n, u32* out) {
    const size_t st = (size_t) gridDim.x * 256; u32 a = 0;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += st) { const uint4 v = w[i]; a += v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) out[0] = a;
}
void tr_read_bw(void* p, double* out) {
    Engine* e = (Engine*) p; const size_t tot = g_wpool.cap / 16;
    const int ns[3] = { 1, 64, 256 };
    for (int q = 0; q < 3; ++q) {
        const size_t per = tot / ns[q]; double best = 1e9;
        for (int r = 0; r < 4; ++r) {
            CK(cudaStreamSynchronize(e->st)); const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < ns[q]; ++i) read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>((const uint4*) g_wpool.base + per * i, per, (u32*) e->rx);
            CK(cudaStreamSynchronize(e->st));
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        out[q] = (double) per * ns[q] * 16 / best / 1e9;
    }
}
// one MTP draft row, milliseconds (average of n)
double tr_mtp_row_ms(void* p, int n) {
    Engine* e = (Engine*) p; if (!e->mtp.ok) return -1;
    e->sync(); const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) e->mtp_row(e->hlast, 3000 + i, 200 + i, true);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n * 1e3;
}
// one round of D draft rows driven by the GPU (draft head over the draft vocabulary), milliseconds (average of n); -1 if unavailable
double tr_draft_ms(void* p, int D, int n) {
    Engine* e = (Engine*) p; if (!e->mtp.ok || e->nv_draft <= 0 || D < 1 || D > KREC - 1) return -1;
    e->round_upload(3000, 200, D); e->draft_chain(D); e->sync();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) { e->round_upload(3000 + i, 200, D); e->draft_chain(D); e->sync(); }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n * 1e3;
}
// host time spent enqueueing one K-token step, and the whole step (milliseconds)
void tr_step_split(void* p, const int* toks, int K, int pos, double* out) {
    Engine* e = (Engine*) p; e->sync();
    const auto t0 = std::chrono::steady_clock::now();
    e->step(toks, K, pos, 2);
    const auto t1 = std::chrono::steady_clock::now();
    e->sync();
    const auto t2 = std::chrono::steady_clock::now();
    e->commit(K, K); e->sync();
    out[0] = std::chrono::duration<double>(t1 - t0).count() * 1e3; out[1] = std::chrono::duration<double>(t2 - t0).count() * 1e3;
}
// draft trees (bench): mean ms of n verification steps of K rows, the last ns leaves (CUDA graphs, synchronised each), at position pos;
// with S > 0 also the draft chain of K - 1 - ns rows with S runner-ups before each step
double tr_tree_ms(void* p, int K, int ns, int pos, int S, int n) {
    Engine* e = (Engine*) p; int toks[8]; for (int k = 0; k < 8; ++k) toks[k] = 3000 + 17 * k;
    double t = 0;
    for (int i = 0; i < n + 3; ++i) {
        e->sync(); const auto t0 = std::chrono::steady_clock::now();
        if (S >= 0 && e->mtp.ok && e->nv_draft > 0) { e->round_upload(toks[0], pos, K - 1 - ns); e->draft_chain(K - 1 - ns, S); }
        e->tns = ns; e->step(S >= 0 ? nullptr : toks, K, pos, 2); e->tns = 0; e->sync();
        if (i >= 3) t += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return t / n * 1e3;
}
unsigned tr_packed_launches(void* p) { return ((Engine*) p)->packed_launches; }
unsigned tr_paired_launches(void* p) { return ((Engine*) p)->paired_launches; }
void tr_prof_dump(int steps) {
    double tot = 0; for (auto& kv : g_times) tot += kv.second.first;
    fprintf(stderr, "kernel profile over %d steps (synchronised, launch latency included):\n", steps);
    for (auto& kv : g_times) fprintf(stderr, "  %-12s %8.3f ms/step  %6.1f us/call  (%5.1f%%)\n", kv.first.c_str(), kv.second.first / steps * 1e3, kv.second.first / kv.second.second * 1e6, kv.second.first / tot * 100);
    g_times.clear();
}
// device memory report on stderr: bytes in use (cudaMemGetInfo) now and at load, and the engine's allocations by tag
void tr_mem_report(void* p, const char* label) {
    Engine* e = (Engine*) p; CK(cudaDeviceSynchronize());
    const size_t u = Engine::mem_used();
    fprintf(stderr, "MEM %s used_MiB=%.1f ctx_base_MiB=%.1f pool_total_MiB=%.1f pool_slack_MiB=%.1f\n", label, u / 1048576.0, e->mem_base / 1048576.0, g_pool.total / 1048576.0, (g_pool.cap - g_pool.used) / 1048576.0);
    for (auto& kv : g_memby) fprintf(stderr, "MEM %s %s %.2f\n", label, kv.first.c_str(), kv.second / 1048576.0);
}
void* tr_load(const char* path, int ctx, int with_mtp) {
    auto* e = new Engine(); e->load(path, ctx, with_mtp != 0);
    e->prewarm(e->mtp.ok, e->mtp.ok ? std::min(3, e->spec_leaves()) : 0);
    return e;
}
int tr_batch_mtp_prefill(void* p, int K, const int* tokens, int slot, int pos, int* next) {
    return p ? ((Engine*) p)->pair_prefill(K, tokens, slot, pos, next) : -1;
}
int tr_batch_mtp_step(void* p, int B, const int* tokens, const int* slots, const int* positions,
                      int* pairs, int* counts) {
    return p ? ((Engine*) p)->pair_step(B, tokens, slots, positions, pairs, counts) : -1;
}
int tr_batch_mtp_chain(void* p, int B, const int* tokens, const int* slots, const int* positions,
                       int depth, int* rows, int* counts) {
    return p ? ((Engine*) p)->pair_step(B, tokens, slots, positions, rows, counts, depth) : -1;
}
// Both entry points are exported in every build. Report the effective
// group width after applying the runtime memory limit.
int tr_batch_prefill_groups(void* p) {
    if (!p) return 0;
    const int rows = ((Engine*) p)->kmax;
    return rows >= 512 ? 4 : rows >= 256 ? 2 : 1;
}
int tr_batch_init(void* p, int capacity) {
    return p ? ((Engine*) p)->batch_init(capacity) : -1;
}
int tr_force_length(void* p, int slot, int enabled) {
    Engine* e = (Engine*) p;
    if (!e || slot < 0 || slot >= (int)e->lengths.size() || e->n_vocab <= 248065) return -1;
    e->forced[slot] = enabled != 0;
    return 0;
}
int tr_batch_step(void* p, int K, const int* tokens, const int* slots, const int* positions, int* next, float* logits) {
    return p ? ((Engine*) p)->batch_step(K, tokens, slots, positions, next, logits) : -1;
}
// Return one final distribution per prompt, never one per input position.
int tr_prompt_heads(void* p, int width, int count, const int* tokens, const int* slots,
                    int pos, int* next, float* logits) {
    if (!p || !tokens || !slots || !next || !logits || count < 1 || count > 128 ||
        pos < 0 || pos > ((Engine*)p)->ctx - count) return -1;
    Engine* e = (Engine*)p;
    if (width == 1) {
        int ids[128], positions[128];
        for (int i=0; i<count; ++i) { ids[i]=slots[0]; positions[i]=pos+i; }
        return e->batch_step(count, tokens, ids, positions, next, logits, true);
    }
    if (count != 128 || (width != 2 && width != 4)) return -1;
    return e->prefill_group(tokens, slots, width, pos, next, logits);
}
int tr_batch_prefill_pair(void* p, const int* tokens, int a, int b, int pos, int* next) {
    const int slots[] = {a, b};
    return p ? ((Engine*) p)->prefill_group(tokens, slots, 2, pos, next) : -1;
}
int tr_batch_prefill_quad(void* p, const int* tokens, const int* slots, int pos, int* next) {
    return p ? ((Engine*) p)->prefill_group(tokens, slots, 4, pos, next) : -1;
}
int tr_batch_prefill(void* p, int K, const int* tokens, int slot, int pos, int* next) {
    if (!p || K < 1 || K > 128 || pos < 0 || pos > ((Engine*) p)->ctx - K) return -1;
    int slots[KMAX], positions[KMAX];
    for (int i = 0; i < K; ++i) { slots[i] = slot; positions[i] = pos + i; }
    return ((Engine*) p)->batch_step(K, tokens, slots, positions, next, nullptr, true);
}
int tr_vocab(void* p) { return ((Engine*) p)->n_vocab; }
long long tr_device_bytes(void* p) { return (long long) ((Engine*) p)->dev_bytes; }
void tr_embed(void* p, int tok, float* out) { ((Engine*) p)->embed(tok, out); }
// evaluate K (<=4) tokens at positions pos.., committing state; logits (K x vocab) copied to `logits` if non-null
void tr_eval(void* p, const int* toks, int K, int pos, float* logits) {
    Engine* e = (Engine*) p;
    e->step(toks, K, pos, logits ? 1 : 0);
    e->sync();
    if (logits) memcpy(logits, e->logits_host, (size_t) (K > KHOST ? 1 : K) * e->n_vocab * 4);   // wider steps: last token only
    e->commit(K, K);
    e->sync();
}
// tests: like tr_eval, but the logits of every token of a narrow step (K <= KLOG with the tensor-core kernel, else as tr_eval); returns the rows copied
int tr_eval_all(void* p, const int* toks, int K, int pos, float* logits) {
    Engine* e = (Engine*) p;
    e->step(toks, K, pos, 3);
    e->sync();
    const int rows = Engine::logit_rows(K);
    memcpy(logits, e->logits_host, (size_t) rows * e->n_vocab * 4);
    e->commit(K, K);
    e->sync();
    return rows;
}
// compares the wide kernels with the decode kernels on identical random inputs; returns the largest relative error
// draft trees (tests): a step of K rows whose last ns are leaves (row K - ns + j: depth j + 1), every row's logits returned; then kept rows
// are committed, the leaf row `leaf` (or -1) as the last of them
int tr_eval_tree(void* p, const int* toks, int K, int ns, int pos, float* logits, int kept, int leaf) {
    Engine* e = (Engine*) p;
    const int rows = Engine::logit_rows(K);
    if (rows != K || ns < 0 || ns > K - 2) return -1;
    e->tns = ns; e->step(toks, K, pos, 3); e->tns = 0;
    e->sync();
    memcpy(logits, e->logits_host, (size_t) rows * e->n_vocab * 4);
    e->commit(K - ns, kept, leaf, pos);
    e->sync();
    return rows;
}
double tr_test_tile(void* p, int il, int K, int which) {
    Engine* e = (Engine*) p; Layer& y = e->L[il]; Mvm& m = which == 0 ? y.A : (which == 1 ? y.B : (which == 2 ? y.C : y.D));
    const int n = m.cols;
    std::vector<float> src((size_t) K * n); srand(1234 + which + il);
    for (auto& v : src) { float u = (rand() % 20000 - 10000) / 10000.0f; v = u * u * u; }
    float* d; CK((cudaMalloc)((void**) &d, src.size() * 4)); CK(cudaMemcpy(d, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
    const int sg = n == 5120 ? 0 : (n == 6144 ? 1 : 2);
    e->prep(3, d, n, n, 0, 0, e->signs[sg], nullptr, 0, nullptr, K);
    e->mvm(m, K); e->sync();
    const int wp = e->out_parts(m, K);
    std::vector<float> wpart((size_t) K * wp * m.yrows), wide((size_t) K * m.yrows, 0.0f); CK(cudaMemcpy(wpart.data(), e->ybuf, wpart.size() * 4, cudaMemcpyDeviceToHost));
    for (int k = 0; k < K; ++k) for (int q = 0; q < wp; ++q) for (int r = 0; r < m.yrows; ++r) wide[(size_t) k * m.yrows + r] += wpart[((size_t) k * wp + q) * m.yrows + r];
    double worst = 0, scale = 0; for (float v : wide) scale = std::max(scale, (double) fabsf(v));
    for (int k = 0; k < K; ++k) {
        {   // narrow records of token k with the scales of wide steps (one per group), so that the decode kernel computes the same sums
            PrepArgs a{}; a.src = d + (size_t) k * n; a.signs = e->signs[sg]; a.n = n; a.G = n / 128; a.wide = 2; a.A = e->A; a.d8 = e->d8; a.sa = e->sa;
            prep_kernel<1><<<dim3(n / 1024, 1), 256, 0, e->st>>>(a, 3);
        }
        { GateArgs ga{}; mvm_kernel<1, 512, 2, true, false><<<dim3(m.chunks, m.parts), 512, MVM_SMEM(1, n / 128, m.parts), e->st>>>(m.w, e->A, e->d8, e->sa, e->ybuf, n / 128, m.parts, m.yrows, nullptr, ga); }
        e->sync();
        std::vector<float> one((size_t) m.parts * m.yrows); CK(cudaMemcpy(one.data(), e->ybuf, one.size() * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < m.rows; ++r) { float t = 0; for (int q = 0; q < m.parts; ++q) t += one[(size_t) q * m.yrows + r]; worst = std::max(worst, (double) fabsf(t - wide[(size_t) k * m.yrows + r]) / scale); }
    }
    CK(cudaFree(d));
    return worst;
}
// host: rows of 256 values -> the 8-bit cache layout of attn_prep_kernel (int8 rows, then FP16 scales per 32); x becomes the dequantised values
void tr_kv8_host(float* x, size_t rows, unsigned char* out) {
    signed char* q = (signed char*) out; half* sc = (half*) (out + rows * 256);
    for (size_t r = 0; r < rows; ++r) for (int g = 0; g < 8; ++g) {
        float* v = x + r * 256 + g * 32; float am = 0; for (int i = 0; i < 32; ++i) am = std::max(am, fabsf(v[i]));
        const float d = am / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f; const half hd = __float2half(d); sc[r * 8 + g] = hd;
        for (int i = 0; i < 32; ++i) { const int t = (int) nearbyintf(v[i] * id); q[r * 256 + g * 32 + i] = (signed char) t; v[i] = __half2float(__float2half((float) t * __half2float(hd))); }
    }
}
// attention on random queries, gates and KV against a double-precision CPU reference; returns the largest relative error
double tr_test_attn(void* p, int il, int L, int K) {
    Engine* e = (Engine*) p; Layer& y = e->L[il]; if (y.recr) return -1;
    const size_t nq = (size_t) K * 24 * 256, nk = (size_t) 4 * e->ctx * 256;
    e->kv_ensure(e->ctx);
    std::vector<float> q(nq), g(nq), a(nq); std::vector<float> kf(nk), vf(nk); std::vector<half> kh(nk), vh(nk); srand(77);
    for (auto& v : q) v = (rand() % 2000 - 1000) / 1000.0f; for (auto& v : g) v = (rand() % 1000) / 1000.0f;
    for (size_t i = 0; i < nk; ++i) { kh[i] = __float2half((rand() % 2000 - 1000) / 1000.0f * 1.5f); vh[i] = __float2half((rand() % 2000 - 1000) / 1000.0f); kf[i] = __half2float(kh[i]); vf[i] = __half2float(vh[i]); }
    CK(cudaMemcpy(e->Q, q.data(), nq * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(e->gate, g.data(), nq * 4, cudaMemcpyHostToDevice));
    if (e->kv8) {                                         // 8-bit cache: quantised on the host, the reference uses the dequantised values
        std::vector<unsigned char> b(e->kv_bytes());
        tr_kv8_host(kf.data(), nk / 256, b.data()); CK(cudaMemcpy(y.kc, b.data(), b.size(), cudaMemcpyHostToDevice));
        tr_kv8_host(vf.data(), nk / 256, b.data()); CK(cudaMemcpy(y.vc, b.data(), b.size(), cudaMemcpyHostToDevice));
    } else { CK(cudaMemcpy(y.kc, kh.data(), nk * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(y.vc, vh.data(), nk * 2, cudaMemcpyHostToDevice)); }
    const int ps = 0;                                     // the trunk always attends from position 0
    if (K <= 8) {                                         // narrow steps: the split kernel, its splits combined here as prep mode 4 does
        e->attn_split(y.kc, y.vc, K, nullptr, L, false); e->sync();
        const int S = (L + K + e->asp - 1) / e->asp;
        std::vector<float> part((size_t) 8 * 24 * e->asmax * 256); std::vector<float2> ml((size_t) 8 * 24 * e->asmax);
        CK(cudaMemcpy(part.data(), e->ybuf, part.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ml.data(), e->aml, ml.size() * 8, cudaMemcpyDeviceToHost));
        for (int k = 0; k < K; ++k) for (int h = 0; h < 24; ++h) {
            const size_t r = ((size_t) k * 24 + h) * e->asmax; float M = -1e30f;
            for (int q = 0; q < S; ++q) M = std::max(M, ml[r + q].x);
            for (int d = 0; d < 256; ++d) {
                float l = 0, o = 0;
                for (int q = 0; q < S; ++q) { const float w = std::exp(ml[r + q].x - M); l += ml[r + q].y * w; o += part[(r + q) * 256 + d] * w; }
                a[(size_t) k * D_INNER + h * 256 + d] = o / l * g[(size_t) k * D_INNER + h * 256 + d];
            }
        }
    } else { e->attn(e->Q, e->gate, y.kc, y.vc, L, e->attn_out, K, ps); e->sync(); CK(cudaMemcpy(a.data(), e->attn_out, nq * 4, cudaMemcpyDeviceToHost)); }
    double worst = 0, scale = 0;
    std::vector<double> ref(nq, 0.0);
    for (int h = 0; h < 24; ++h) for (int k = 0; k < K; ++k) {
        const float* qv = &q[((size_t) k * 24 + h) * 256];
        const float *kb = &kf[(size_t) (h / 6) * e->ctx * 256], *vb = &vf[(size_t) (h / 6) * e->ctx * 256];
        const int n = L + k + 1; std::vector<double> sc(n); double m = -1e300, su = 0;
        for (int t = ps; t < n; ++t) { double d = 0; for (int i = 0; i < 256; ++i) d += (double) qv[i] * kb[(size_t) t * 256 + i]; sc[t] = d / 16.0; m = std::max(m, sc[t]); }
        for (int t = ps; t < n; ++t) { sc[t] = std::exp(sc[t] - m); su += sc[t]; }
        double* r = &ref[(size_t) k * D_INNER + h * 256];
        for (int t = ps; t < n; ++t) for (int i = 0; i < 256; ++i) r[i] += sc[t] / su * vb[(size_t) t * 256 + i];
        for (int i = 0; i < 256; ++i) r[i] *= g[(size_t) k * D_INNER + h * 256 + i];
    }
    for (double v : ref) scale = std::max(scale, std::fabs(v));
    for (size_t i = 0; i < nq; ++i) worst = std::max(worst, std::fabs(a[i] - ref[i]) / scale);
    return worst;
}
void tr_reset(void* p) { ((Engine*) p)->reset_state(); }
void tr_rank_stats(void* p, double* out) { memcpy(out, ((Engine*) p)->rank_st, sizeof(((Engine*) p)->rank_st)); }
void tr_spec_hist(void* p, double* out) { memcpy(out, ((Engine*) p)->spec_hist, sizeof(((Engine*) p)->spec_hist)); }

// greedy generation.  prompt: n tokens; D drafts per round (0 = plain).  Returns number of generated tokens; stats: [rounds, accepted drafts, mtp calls]
int tr_generate(void* p, const int* prompt, int n, int max_new, const int* eos, int n_eos, int D, int* out, double* stats) {
    Engine* e = (Engine*) p;
    auto is_eos = [&](int t) { for (int i = 0; i < n_eos; ++i) if (eos[i] == t) return true; return false; };
    e->reset_state();
    if (D > KREC - 1) D = KREC - 1;
    while (D > 0 && Engine::logit_rows(1 + D) != 1 + D) --D;   // the verification step needs every token's logits
    if (D > 0 && !e->mtp.ok) D = 0;
    double rounds = 0, accepted = 0, drafts = 0, kept_total = 0;
    for (double& h : e->spec_hist) h = 0;
    // ---- prefill
    int pos = 0; int last_logit_k = 0; int last_K = 1;
    while (pos < n) {
        int K = std::min(std::min(128, e->kmax), n - pos);
        int toks[KMAX]; for (int k = 0; k < K; ++k) toks[k] = prompt[pos + k];
        bool last = pos + K == n; last_K = K;
        e->step(toks, K, pos, last ? 2 : 0);
        e->sync();
        e->commit(K, K);
        // MTP catch-up rows for positions with a known next token: row (t_{j+1}, h_j) at kv position j+1
        if (D > 0) e->mtp_catchup(e->hlast, prompt + pos + 1, std::min(K, n - 1 - pos), pos + 1);
        last_logit_k = Engine::logit_rows(K) - 1;
        pos += K;
    }
    int cur_tok = Engine::argmax_tok(e->am_host[last_logit_k]);
    const auto t_dec0 = std::chrono::steady_clock::now();
    int out_n = 0;
    out[out_n++] = cur_tok;
    bool done = is_eos(cur_tok);
    // hidden of the last processed trunk token is hlast[last_logit_k] -- copy to a stable buffer
    float* h_last = e->h_last;
    if (!h_last) CK((cudaMalloc)((void**) &h_last, D_MODEL * 4));
    CK(cudaMemcpyAsync(h_last, e->hlast + (size_t) (last_K - 1) * D_MODEL, D_MODEL * 4, cudaMemcpyDeviceToDevice, e->st));
    // speculation driven by the GPU: a round is one graph of D draft rows (draft tokens and their embedding rows stay on the device) and one
    // verification step, then a single synchronisation; the rollback replay and the MTP catch-up are queued with the next round
    static const bool sprof = getenv("TR_SPEC_PROF") != nullptr;       // time the phases of a round (synchronised): spec_hist[9..11], rounds timed [12]
    auto tnow = [] { return std::chrono::steady_clock::now(); };
    auto tsec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    // adaptive draft length (TR_SPEC_FIXED=1: always D): each round drafts the d <= D (or none, a plain round) that maximises expected
    // tokens per second, E(d) / T(d).
    //   T(d): the measured time of rounds with d drafts, from one synchronisation to the next (drafts, verification, the previous round's
    //   rollback and catch-up, host work; graph captures taken out), per context bucket (powers of two from 1K) as a running average,
    //   kept across calls.  Widths not yet measured in a bucket are interpolated (extrapolated) from the measured ones (the slope of
    //   the nearest bucket with two widths measured, else 12% of the time per draft) and taken 3% cheaper, so a width that may win gets
    //   measured.  A bucket without measurements first runs one round with min(D, 3) drafts and one with 1.  A width whose graphs are
    //   not captured yet also pays the mean capture time per missing graph, spread over the rounds left in the call.
    //   E(d) = 1 + sum over k <= d of alpha_1 .. alpha_k, alpha_k the acceptance probability of draft position k given 1 .. k-1 were
    //   accepted: counts per position, decayed every round (window ~33 rounds, so a position not drafted lately falls back to its
    //   prior); positions from 2 on are shrunk (2 trials) to their pooled rate (similar for all of them), which is shrunk to 0.9 alpha_1.
    //   Every 8th round drafts one more than the choice (a probe, unless far worse), so the rates beyond it stay current; a plain round
    //   needs no rates, and every 8th one in a row drafts one token instead.
    //   The rate E(d) / T(d) is then moved toward the rate measured in rounds with d drafts (tokens kept per second; counts decayed
    //   every round, window ~20 rounds, weight n / (n + 8), so a width not chosen lately falls back to the model): which positions fail
    //   depends on the text and on where rounds start, which the per-position rates do not capture (on repetitive text one width can
    //   keep a hard token out of the drafts).
    // Draft trees: a round may also verify the runner-up drafts of depths 1 .. s as leaves (their rows after the chain's, see tree_row;
    // exact like every other row).  When the chain fails at depth k <= s and the verified token is the runner-up, the leaf and the token
    // after it are kept too (the leaf's inputs, key and value move to its depth's row before the rollback replay, tree_gather_kernel).
    // E(d, s) adds reach_k (1 - alpha_k) gamma_k for k <= s (gamma: decayed leaf successes when the chain fails beside a leaf); T(d, s) is
    // measured per bucket like T(d), and a (d, s) is chosen only once measured: it is first tried by every other probe.
    // TR_SPEC_NOPLAIN=1: never plain.  TR_SPEC_TRACE=1: one line per round on stderr.
    static const bool adapt = getenv("TR_SPEC_FIXED") == nullptr;
    static const bool plain_ok = getenv("TR_SPEC_NOPLAIN") == nullptr;
    static const bool trace = getenv("TR_SPEC_TRACE") != nullptr;
    static const bool spec_cf = !getenv("TR_SPEC_CF") || atoi(getenv("TR_SPEC_CF")) != 0;   // counterfactual credit to narrower widths (below)
    // draft trees: the runner-up drafts of depths 1 .. s are verified too (leaves), s chosen with d per round up to TR_SPEC_SIB
    // (TR_SPEC_SIBFIX=s: always s, up to d)
    const int sib_n = e->spec_leaves();
    static const int sib_fixed = getenv("TR_SPEC_SIBFIX") ? atoi(getenv("TR_SPEC_SIBFIX")) : -1;
    const int sib_max = e->rank_on ? 0 : sib_n; int sib_pick = 0;
    // sm_75 (emulated tensor cores): where small steps use dp4a and wider ones the tensor-core kernel, the cost jumps at the switch and
    // wider steps do not pay; adaptive drafting stays below the switch
    if (adapt && e->cc < 80 && g_mma_min > 2 && D > g_mma_min - 2) D = g_mma_min - 2;
    for (int k = 0; k < KREC; ++k) {                            // earlier calls (other text) count less
        e->sp_s[k] *= 0.25; e->sp_c[k] *= 0.25; e->lf_s[k] *= 0.25; e->lf_c[k] *= 0.25;
    }
    for (int k = 0; k < KREC * KREC; ++k) { e->sp_kk[k] *= 0.25; e->sp_tt[k] *= 0.25; e->sp_nn[k] *= 0.25; }
    auto bucket = [](int p) { int b = 0; while (b < 7 && (1024 << b) <= p) ++b; return b; };
    // T(d) in bucket b; < 0 when nothing is measured there
    auto cost = [&](int b, int d) -> double {
        const double* T = e->sp_t[b]; const int* N = e->sp_n[b];
        if (N[d]) return T[d];
        int lo = -1, hi = -1;
        for (int j = d - 1; j >= 0 && lo < 0; --j) if (N[j]) lo = j;
        for (int j = d + 1; j <= D && hi < 0; ++j) if (N[j]) hi = j;
        double v;
        if (lo >= 0 && hi >= 0) v = T[lo] + (T[hi] - T[lo]) * (d - lo) / (hi - lo);
        else if (lo >= 0 || hi >= 0) {
            const int p = lo >= 0 ? lo : hi; int q = -1;                    // second point on the same side
            if (lo >= 0) { for (int j = p - 1; j >= 0 && q < 0; --j) if (N[j]) q = j; }
            else { for (int j = p + 1; j <= D && q < 0; ++j) if (N[j]) q = j; }
            double slope = 0.12 * T[p];
            if (q >= 0) slope = (T[p] - T[q]) / (p - q);
            else for (int o = 1, found = 0; o < 8 && !found; ++o) for (int bb : { b - o, b + o }) {   // the nearest bucket with p and one more
                if (found || bb < 0 || bb > 7 || !e->sp_n[bb][p]) continue;
                int j = -1; for (int u = 1; u < KREC && j < 0; ++u) { if (p - u >= 0 && e->sp_n[bb][p - u]) j = p - u; else if (p + u < KREC && e->sp_n[bb][p + u]) j = p + u; }
                if (j >= 0) { slope = (e->sp_t[bb][p] - e->sp_t[bb][j]) / (p - j) * T[p] / e->sp_t[bb][p]; found = 1; }
            }
            v = std::max(T[p] + slope * (d - p), 0.5 * T[p]);
        } else return -1;
        return 0.97 * v;
    };
    double alpha[KREC + 1];
    auto rates = [&] {
        alpha[1] = (e->sp_s[0] + 2 * 0.75) / (e->sp_c[0] + 2);
        double s = 0, c = 0; for (int k = 1; k < KREC; ++k) { s += e->sp_s[k]; c += e->sp_c[k]; }
        const double pool = (s + 2 * 0.9 * alpha[1]) / (c + 2);
        for (int k = 2; k <= KREC; ++k) alpha[k] = (e->sp_s[k - 1] + 2 * pool) / (e->sp_c[k - 1] + 2);
    };
    int plain_run = 0, ri = 0;
    const int da = std::min(D, 3);                              // the wider measured width of a new bucket (each width captures graphs)
    if (D > 0) e->sync();                                       // the prefill's last catch-up is not part of the first round
    auto t_prev = tnow(); double cap_prev = e->cap_sec;
    while (D > 0 && e->nv_draft > 0 && !done && out_n < max_new) {
        int dr = D;
        const int b = bucket(pos);
        if (adapt) {
            if (!e->sp_n[b][da]) dr = da;
            else if (!e->sp_n[b][1]) dr = 1;
            else {
                rates();
                const double cap = e->cap_n ? e->cap_sec / e->cap_n : 0;
                auto missing = [&](int d, int s) {              // graphs a round of d drafts and s leaves would capture: its step (both state copies), its drafts
                    if (!e->use_graphs || g_prof) return 0;
                    int m = 0; for (int c = 0; c < 2; ++c) m += !e->graphs.count(((1 + d + s) * 2 + c) * 4 + 2 + 100 * s);
                    return m + (d > 0 && !e->dgraphs.count(d + 16 * s));
                };
                // T(d, s): measured, else T(d) plus s leaf rows, a leaf row taken as 30% of a draft's slope (a draft row costs more than a
                // verified row; 3% optimistic, as cost())
                double lcost = -1;
                auto cost2 = [&](int d, int s) -> double {
                    const int i = d + KREC * s;
                    if (s == 0) return cost(b, d);
                    if (e->sp_n[b][i]) return e->sp_t[b][i];
                    const double c0 = cost(b, d);
                    if (lcost < 0) {                            // a leaf's cost: measured in this bucket (mean over measured (d', s'))
                        double sm = 0; int nm = 0;
                        for (int dd = 1; dd <= D; ++dd) for (int ss = 1; ss <= dd; ++ss) if (e->sp_n[b][dd + KREC * ss] && e->sp_n[b][dd]) { sm += (e->sp_t[b][dd + KREC * ss] - e->sp_t[b][dd]) / ss; ++nm; }
                        if (nm) lcost = std::max(0.0, sm / nm);
                        else { const double c1 = d + 1 <= D ? cost(b, d + 1) : 2 * c0 - cost(b, d - 1); lcost = 0.3 * std::max(0.0, c1 - c0); }
                    }
                    return 0.97 * (c0 + s * lcost);
                };
                auto rate = [&](int d, int s, double ex) {  // the model's rate, moved toward the rate measured with (d, s)
                    const int i = d + KREC * s;
                    const double c = cost2(d, s), r = ex / (c + missing(d, s) * cap * ex / std::max(1, max_new - out_n)), n = e->sp_nn[i];
                    return n > 0 ? (n * e->sp_kk[i] / e->sp_tt[i] + 8 * r) / (n + 8) : r;
                };
                // leaves: gamma_k, the chance that the runner-up of depth k is the verified token when the draft is not (prior 0.4, pooled)
                double gam[KREC + 1];
                { double ls = 0, lc = 0; for (int k = 0; k < KREC; ++k) { ls += e->lf_s[k]; lc += e->lf_c[k]; }
                  const double pool = (ls + 4 * 0.4) / (lc + 4);
                  for (int k = 1; k <= KREC; ++k) gam[k] = (e->lf_s[k - 1] + 4 * pool) / (e->lf_c[k - 1] + 4); }
                // a configuration with leaves is chosen only once measured in this bucket; it is first tried by a probe
                // (below 8K positions: a leaf adds a pass of the narrow attention over the whole context, while what it gains does not grow)
                auto leaf_ok = [&](int d, int s) { return b < 4 && s <= std::min(d, sib_max) && 1 + d + s <= KREC && Engine::logit_rows(1 + d + s) == 1 + d + s && !(e->cc < 80 && g_mma_min > 2 && 1 + d + s >= g_mma_min); };
                double best = 0, ex = 1, pr = 1, ex_at[KREC + 1] = { 1 }, reach[KREC + 1] = { 1 }, el_at[KREC + 1][KREC + 1] = {};
                int best_s[KREC + 1] = {};
                if (plain_ok) { best = rate(0, 0, 1); dr = 0; }
                for (int d = 1; d <= D; ++d) {
                    reach[d - 1] = pr; pr *= alpha[d]; ex += pr; ex_at[d] = ex;
                    double bd = 0; double el = 0;
                    for (int s = 0; s <= d; ++s) {
                        if (s > 0) { if (!leaf_ok(d, s)) break; el += reach[s - 1] * (1 - alpha[s]) * gam[s]; }
                        el_at[d][s] = el;
                        if (s > 0 && !e->sp_n[b][d + KREC * s]) continue;
                        const double r = rate(d, s, ex + el);
                        if (r > bd) { bd = r; best_s[d] = s; }
                    }
                    if (bd > best) { best = bd; dr = d; }
                }
                int ps = -1;
                if (dr == 0) { if (++plain_run >= 8) dr = 1; }
                else if (++ri % 8 == 0) {                       // probe, unless far worse (a new graph): every other probe one more leaf, if allowed
                    const int s1 = best_s[dr] + 1;
                    if ((ri / 8) % 2 == 1 && sib_max > 0 && leaf_ok(dr, s1) && rate(dr, s1, ex_at[dr] + el_at[dr][s1]) > 0.9 * best) ps = s1;
                    else if (dr < D && rate(dr + 1, best_s[dr + 1], ex_at[dr + 1] + el_at[dr + 1][best_s[dr + 1]]) > 0.9 * best) ++dr;
                }
                if (dr > 0) plain_run = 0;
                sib_pick = ps >= 0 ? ps : best_s[dr];
            }
        }
        const bool timed = sprof;
        auto t0 = tnow();
        if (timed) e->sync();
        // draft tree: the runner-ups of draft rows 0 .. ns - 1 verified as leaves (depths 1 .. ns) after the chain's rows
        int ns = dr > 0 ? std::min(adapt && sib_max > 0 ? sib_pick : 0, dr) : 0;   // TR_SPEC_FIXED: leaves only with TR_SPEC_SIBFIX
        if (sib_fixed >= 0) ns = std::min(sib_fixed, dr);
        while (ns > 0 && (1 + dr + ns > KREC || Engine::logit_rows(1 + dr + ns) != 1 + dr + ns)) --ns;
        e->round_upload(cur_tok, pos, dr);
        if (dr > 0) e->draft_chain(dr, ns);
        else e->mtp_catchup(h_last, nullptr, 1, pos, e->tok_rows);   // the MTP row (cur_tok, h_last) at pos
        if (timed) { e->sync(); const auto t1 = tnow(); e->spec_hist[11] += tsec(t0, t1); t0 = t1; }
        const int K = 1 + dr;
        e->tns = ns; e->step(nullptr, K + ns, pos, 2); e->tns = 0;
        e->sync();
        const auto t_end = tnow(); double t_round;
        if (timed) { e->spec_hist[9] += tsec(t0, t_end); t0 = t_end; }
        {                                                       // the round's time
            const double t = t_round = std::max(tsec(t_prev, t_end) - (e->cap_sec - cap_prev), 1e-6);
            double& T = e->sp_t[b][dr + KREC * ns]; int& N = e->sp_n[b][dr + KREC * ns];
            if (N == 0) T = t;
            else if (N == 1) T = std::min(T, t);                // the first launch of a new graph uploads it
            else T = 0.8 * T + 0.2 * std::min(t, 1.5 * T);
            if (N < 1000) ++N;
            if (trace) fprintf(stderr, "spec pos %d b %d dr %d t %.3f ms T %.3f ms capture %.3f ms", pos, b, dr, t * 1e3, T * 1e3, (e->cap_sec - cap_prev) * 1e3);
        }
        t_prev = t_end; cap_prev = e->cap_sec;
        drafts += dr;
        int drafted[KREC]; for (int d = 0; d < dr; ++d) drafted[d] = e->h_tok[d];
        int a = 0, next = 0;
        for (int k = 0; k < K; ++k) {
            next = Engine::argmax_tok(e->am_host[k]);
            if (k < dr) { if (next == drafted[k]) a++; else break; }
        }
        const int a_chain = a; int leaf = -1;
        if (a < ns) {                                           // the chain failed at depth a + 1: its leaf may hold the verified token
            e->spec_hist[13] += 1;
            if (next == e->h_tok[K + a - 1]) {
                leaf = K + a; drafted[a] = next; ++a; e->spec_hist[14] += 1;
                next = Engine::argmax_tok(e->am_host[leaf]);
            }
        }
        if (trace) fprintf(stderr, " a %d leaves %d leaf %d\n", a, ns, leaf);
        if (e->rank_on && dr > 0) {                             // draft positions evaluated after a correct prefix: 0 .. min(a, dr - 1)
            static std::vector<float> lg; lg.resize(e->nv_draft);
            for (int k = 0; k <= std::min(a, dr - 1); ++k) {
                CK(cudaMemcpy(lg.data(), e->rank_buf + (size_t) k * e->draft_yrows, (size_t) e->nv_draft * 4, cudaMemcpyDeviceToHost));
                const int tt = Engine::argmax_tok(e->am_host[k]);
                const float v = lg[tt]; int r = 0; float m1 = -1e38f, m2 = -1e38f;
                for (int i = 0; i < e->nv_draft; ++i) { const float x = lg[i]; r += x > v || (x == v && i < tt); if (x > m1) { m2 = m1; m1 = x; } else if (x > m2) m2 = x; }
                double z = 0; for (int i = 0; i < e->nv_draft; ++i) z += std::exp((double) lg[i] - m1);
                const double p2 = std::exp((double) m2 - m1) / z, mg = m1 - m2;
                double* R = e->rank_st[k];
                R[r == 0 ? 0 : r == 1 ? 1 : r == 2 ? 2 : r == 3 ? 3 : r < 8 ? 4 : 5] += 1;
                const int oc = r == 0 ? 0 : r == 1 ? 1 : 2;
                const int mb = mg < 0.5 ? 0 : mg < 1 ? 1 : mg < 2 ? 2 : mg < 4 ? 3 : 4;
                const int pb = p2 < 0.05 ? 0 : p2 < 0.1 ? 1 : p2 < 0.2 ? 2 : p2 < 0.3 ? 3 : 4;
                R[6 + mb * 3 + oc] += 1; R[21 + pb * 3 + oc] += 1;
            }
        }
        const int kept = 1 + a;
        for (int d = 0; d < KREC * KREC; ++d) { e->sp_kk[d] *= 0.95; e->sp_tt[d] *= 0.95; e->sp_nn[d] *= 0.95; }
        for (int d = 0; d < KREC; ++d) { e->sp_s[d] *= 0.97; e->sp_c[d] *= 0.97; e->lf_s[d] *= 0.97; e->lf_c[d] *= 0.97; }
        e->sp_kk[dr + KREC * ns] += kept; e->sp_tt[dr + KREC * ns] += t_round; e->sp_nn[dr + KREC * ns] += 1;
        // what fewer drafts would have kept is known exactly (a chain of d' < dr drafts keeps min(a_chain, d') + 1 tokens): it is
        // credited to (d', no leaves) at that width's round time, so the measured rates of narrower widths stay current although they
        // are not run (on long repetitive text a third draft that is never kept otherwise keeps its share from earlier rounds)
        if (adapt && spec_cf) for (int d2 = 1; d2 < dr; ++d2) {
            const double tc = e->sp_n[b][d2] ? e->sp_t[b][d2] : cost(b, d2) / 0.97;
            if (tc > 0) { e->sp_kk[d2] += std::min(a_chain, d2) + 1; e->sp_tt[d2] += tc; e->sp_nn[d2] += 1; }
        }
        if (a_chain < ns) { e->lf_c[a_chain] += 1; e->lf_s[a_chain] += leaf >= 0; }
        e->commit(K, kept, leaf, pos);
        rounds++; accepted += a; kept_total += kept;
        e->spec_hist[a] += 1;
        for (int k = 1; k <= std::min(a_chain + 1, dr); ++k) { e->sp_s[k - 1] += k <= a_chain ? 1.0 : 0.0; e->sp_c[k - 1] += 1; }
        e->mtp_catchup(e->hlast, nullptr, a, pos + 1, e->tok_rows + 1120);
        CK(cudaMemcpyAsync(h_last, e->hlast + (size_t) a * D_MODEL, D_MODEL * 4, cudaMemcpyDeviceToDevice, e->st));
        if (timed) { e->sync(); t_prev = tnow(); e->spec_hist[10] += tsec(t0, t_prev); e->spec_hist[12] += 1; }
        pos += kept;
        for (int i = 0; i < a && out_n < max_new; ++i) { out[out_n++] = drafted[i]; if (is_eos(drafted[i])) { done = true; break; } }
        if (!done) { cur_tok = next; if (out_n < max_new) out[out_n++] = cur_tok; done = is_eos(cur_tok); }
    }
    while (!done && out_n < max_new) {
        if (D == 0) {
            e->step(&cur_tok, 1, pos, 2); e->sync(); e->commit(1, 1);
            cur_tok = Engine::argmax_tok(e->am_host[0]);
            pos++;
            out[out_n++] = cur_tok; done = is_eos(cur_tok);
            if (is_eos(cur_tok)) break;
            continue;
        }
        // drafts: rows at kv positions pos (embed cur_tok, h_last), pos+1, ...
        int drafted[KREC]; int dn = 0; const float* hp = h_last;
        for (int d = 0; d < D; ++d) {
            const int t = d == 0 ? cur_tok : drafted[d - 1];
            drafted[d] = e->mtp_row(hp, t, pos + d, true); drafts++;
            hp = e->mtp.h_next; dn++;
            // note: the h_next pointer is overwritten by the next row; it is consumed by the next row before being overwritten (hnorm reads it first)
        }
        int batch[KREC]; batch[0] = cur_tok; for (int d = 0; d < D; ++d) batch[1 + d] = drafted[d];
        const int K = 1 + D;
        e->step(batch, K, pos, 2); e->sync();
        // verify
        int a = 0; int next = 0;
        for (int k = 0; k < K; ++k) {
            next = Engine::argmax_tok(e->am_host[k]);
            if (k < D) { if (next == drafted[k]) a++; else break; }
        }
        // emitted tokens: drafted[0..a-1] then `next` (the argmax after the last kept token)
        const int kept = 1 + a;
        e->commit(K, kept);
        rounds++; accepted += a; kept_total += kept;
        e->spec_hist[a] += 1;
        // MTP catch-up for the accepted drafts using the trunk's hiddens (rows at kv pos pos+1..pos+a)
        // hidden of batch index k is hlast[k] (trunk hidden for pos+k); row for drafted[i] (position pos+1+i) uses hlast[i]
        e->mtp_catchup(e->hlast, drafted, a, pos + 1);
        CK(cudaMemcpyAsync(h_last, e->hlast + (size_t) a * D_MODEL, D_MODEL * 4, cudaMemcpyDeviceToDevice, e->st));
        pos += kept;
        // output: accepted drafts then `next`
        for (int i = 0; i < a && out_n < max_new; ++i) { out[out_n++] = drafted[i]; if (is_eos(drafted[i])) { done = true; break; } }
        if (!done) { cur_tok = next; if (out_n < max_new) out[out_n++] = cur_tok; done = is_eos(cur_tok); }
        }
    e->sync();
    if (h_last != e->h_last) CK(cudaFree(h_last));
    if (stats) { stats[0] = rounds; stats[1] = accepted; stats[2] = drafts; stats[3] = kept_total; stats[4] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count(); }
    return out_n;
}
}

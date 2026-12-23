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
            if (sh >= 6) __syncthreads(); else __syncwarp();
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
void instantiate() {
cudaFuncSetAttribute(prep_kernel<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<4>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
cudaFuncSetAttribute(prep_kernel<8>,cudaFuncAttributeMaxDynamicSharedMemorySize,0);
}

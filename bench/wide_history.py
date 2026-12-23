"""Exercise the actual wide convolution body with last tile scheduled first.

Use one value channel (no block reduction). Compare in-place history and
every output to disjoint history in forward order, without requiring a GPU.
"""
import pathlib
import re
import subprocess
import tempfile

src = pathlib.Path(__file__).resolve().parents[1] / "src"
source = (src / "engine.cu").read_text()

# The grouped history store specializes the final three rows of a full chunk.
# Flag a changed launch contract before a shorter chunk can read past its end.
launches = re.findall(r"convqk_wide_kernel<16, true><<<.*?>>>\((.*?)\);",
                      (src / "pair.hpp").read_text(), re.S)
if not launches or any(args.split(",")[-3].strip() != "128" for args in launches):
    raise ValueError("grouped convolution requires 128 input rows")


def function(start):
    i = source.index(start)
    return source[i:source.index("\n}", i) + 2]


code = r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(x)
#define __shared__
#define __syncthreads()
struct int4 { int x, y, z, w; };
struct Index { int x, y, z; } blockIdx, threadIdx;
constexpr int QKV = 10240;
float warp_sum(float) { std::abort(); }
float silu_f(float x) { return x / (1 + expf(-x)); }
"""
code += function("template <int GRP = 1>\n__device__ __forceinline__ float part_sum(")
code += "\n" + function("__device__ __forceinline__ int prompt_slot(")
code += "\n" + function("template <int TT, bool Group = false>\n__global__ __launch_bounds__(128) void convqk_wide_kernel")
code += r"""
int main() {
    constexpr int parts = 3, rows = QKV + 6144, ch = 4097;
    blockIdx.x = ch / 128;
    threadIdx.x = ch % 128;
    std::vector<float> y(128 * parts * rows), weights(4 * QKV, .25f);
    std::vector<float> ref(128 * QKV), out(ref.size());
    for (int r = 0; r < 128 * parts; ++r) y[r * rows + ch] = (r + 1) / 128.f;
    for (int n = 9; n <= 128; ++n) {
        std::vector<float> history(3 * QKV, .125f), expected(history.size()), state(history);
        const int last = (n - 1) / 16;
        for (int i = 0; i <= last; ++i) {
            blockIdx.y = i;
            convqk_wide_kernel<16>(y.data(), parts, rows, weights.data(), history.data(),
                                   expected.data(), ref.data(), n);
        }
        for (int i = last; i >= 0; --i) {
            blockIdx.y = i;
            convqk_wide_kernel<16>(y.data(), parts, rows, weights.data(), state.data(),
                                   state.data(), out.data(), n);
        }
        for (int t = 0; t < n; ++t) if (out[t * QKV + ch] != ref[t * QKV + ch]) {
            fprintf(stderr, "K=%d output mismatch at %d\n", n, t);
            return 1;
        }
        for (int j = 0; j < 3; ++j) {
            float v = part_sum(y.data() + (n-3+j) * parts * rows + ch, parts, rows);
            if (state[3*ch+j] != v || expected[3*ch+j] != v) return 2;
        }
    }
    puts("wide history: all 120 widths passed");

    // Independent reference calls use disjoint history and contiguous slices.
    // The grouped path operates in place, with stale state on fresh prompts.
    constexpr int stride = 3 * QKV;
    const int ids[] = {127, 0, 65, 9};
    const int4 slots{ids[0], ids[1], ids[2], ids[3]};
    y.resize(4 * 128 * parts * rows);
    ref.resize(4 * 128 * QKV);
    out.resize(ref.size());
    for (int r = 0; r < 4 * 128 * parts; ++r) y[r * rows + ch] = (r + 1) / 512.f;
    for (int width : {2, 4}) for (bool reset : {false, true}) {
        std::vector<float> state(128 * stride, -7.f);
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < 3; ++j) state[ids[i]*stride + 3*ch+j] = 1.f + 3*i+j;
        auto expected = state;
        std::fill(out.begin(), out.end(), -1.f);
        for (int i = 0; i < width; ++i) {
            std::vector<float> history(stride);
            int off = ids[i] * stride;
            if (!reset) std::copy_n(state.data()+off, stride, history.data());
            for (int t = 0; t < 8; ++t) {
                blockIdx.y = t;
                convqk_wide_kernel<16>(y.data()+i*128*parts*rows, parts, rows, weights.data(),
                    history.data(), expected.data()+off, ref.data()+i*128*QKV, 128);
            }
        }
        for (int t = 7; t >= 0; --t) for (int i = width-1; i >= 0; --i) {
            blockIdx.y = t;
            blockIdx.z = i;
            convqk_wide_kernel<16, true>(y.data(), parts, rows, weights.data(),
                state.data(), state.data(), out.data(), 128, slots, reset);
        }
        // Verify each slot's last three raw inputs independently of
        // the single-stream kernel and its variable-width tail path.
        for (int i = 0; i < width; ++i) for (int j = 0; j < 3; ++j) {
            const int row = 128*i + 125 + j;
            float sum = 0.f;
            for (int part = 0; part < parts; ++part)
                sum += y[(row*parts + part)*rows + ch];
            if (state[ids[i]*stride + 3*ch + j] != sum) return 5;
        }
        if (state != expected) return 3;
        for (int t = 0; t < 512; ++t)
            if (out[t*QKV+ch] != (t < width*128 ? ref[t*QKV+ch] : -1.f)) return 4;
    }
    puts("grouped history: pairs and quads match for reset and continuation");
}
"""
with tempfile.TemporaryDirectory() as directory:
    binary = pathlib.Path(directory) / "history"
    subprocess.run(["c++", "-O2", "-std=c++17", "-x", "c++", "-", "-o", binary],
                   input=code, text=True, check=True)
    subprocess.run([binary], check=True)

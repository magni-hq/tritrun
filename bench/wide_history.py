"""Exercise the actual wide convolution body with last tile scheduled first.

Use one value channel (no block reduction). Compare in-place history and
every output to disjoint history in forward order, without requiring a GPU.
"""
import pathlib
import subprocess
import tempfile

source = (pathlib.Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()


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
struct Index { int x, y; } blockIdx, threadIdx;
constexpr int QKV = 10240;
float warp_sum(float) { std::abort(); }
float silu_f(float x) { return x / (1 + expf(-x)); }
"""
code += function("template <int GRP = 1>\n__device__ __forceinline__ float part_sum(")
code += "\n" + function("template <int TT>\n__global__ __launch_bounds__(128) void convqk_wide_kernel")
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
}
"""
with tempfile.TemporaryDirectory() as directory:
    binary = pathlib.Path(directory) / "history"
    subprocess.run(["c++", "-O2", "-std=c++17", "-x", "c++", "-", "-o", binary],
                   input=code, text=True, check=True)
    subprocess.run([binary], check=True)

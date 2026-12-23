// Driven by check_chain_gdn.py. Compare sampled CPU warps on both paths.
// The full-device bitwise check and timings live in chain_gdn.cu.
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
constexpr int QKV = 10240, D_INNER = 6144, GATE96 = 96;
constexpr int words = 48 * 128 * 128, prefix_capacity = 6;
struct dim3 { int x, y, z; };
thread_local dim3 blockIdx, threadIdx;
void pdl_launch() { abort(); }
void pdl_wait() { abort(); }
int tree_row(int, int, int, bool&) { abort(); }
float softplus_f(float x) { return x > 20 ? x : logf(1.f + expf(x)); }

std::barrier sync32(32);
float partial[32];
float warp_sum(float value) {
    int lane = threadIdx.x % 32;
    partial[lane] = value;
    sync32.arrive_and_wait();
    if (!lane) {
        for (int step = 16; step; step /= 2)
            for (int i = 0; i < step; ++i) partial[i] += partial[i + step];
    }
    sync32.arrive_and_wait();
    value = partial[0];
    sync32.arrive_and_wait();
    return value;
}

#include "kernels.hpp"

struct Layer {
    float *g_raw, *dt_bias, *ssm_a, *gdn[1];
};

struct Tile {
    int K, verify_width;
    float *qkv, *gout, *prefix;
    int *slots, *positions;
    Layer y;
    bool expect_chain;
    int calls = 0;

    template<class Kernel, class... Args>
    void launch(Kernel kernel, dim3 grid, int threads, Args... args) {
        ++calls;
        assert(calls == 1);
        assert(grid.x == 48 && grid.y == 16 && threads == 256);
        assert(grid.z == (expect_chain ? K / verify_width : K));
        for (int i = 0; i < grid.z; ++i) {
            blockIdx.z = i;
            kernel(args...);
        }
    }

    void dispatch() {
#include "dispatch.hpp"
    }
};

void check(int width, int chains, bool verify, bool enabled) {
    constexpr int scratch = prefix_capacity * 3 * QKV;
    constexpr int output = (8 + prefix_capacity) * words + scratch;
    std::vector<float> ref(output + 8 * D_INNER), input(8 * (QKV + GATE96) + 96);
    std::mt19937 rng(229 + chains + width);
    for (auto& f : ref) f = std::uniform_real_distribution<float>(-.5f, .5f)(rng);
    for (auto& f : input) f = std::uniform_real_distribution<float>(-.1f, .1f)(rng);
    auto actual = ref;
    int slots[8], positions[8];
    int rows = width * chains;
    for (int i = 0; i < rows; ++i) {
        slots[i] = (7 + 3 * (i / width)) % 8;
        positions[i] = (verify ? 1 + slots[i] * 32 : 0) + i % width;
    }
    auto q = input.data(), g = q + 8 * QKV, dt = g + 8 * GATE96, a = dt + 48;
    std::vector<std::thread> threads;
    for (int lane = 0; lane < 32; ++lane) threads.emplace_back([&, lane]() {
        // Include both ends of the 48-head and 128-column ranges.
        for (int h : {0, 17, 47}) {
            threadIdx.x = 32 * (h % 8) + lane;
            blockIdx.x = h;
            blockIdx.y = h % 16;
            for (int i = 0; i < rows; ++i) {
                blockIdx.z = i;
                batch_gdn_kernel(q, g, dt, a, ref.data(), ref.data() + output, rows, slots,
                    positions, verify ? ref.data() + 8 * words + scratch : nullptr, width);
            }
            Tile tile{rows, width, q, actual.data() + output,
                      verify ? actual.data() + 8 * words : nullptr, slots, positions,
                      {g, dt, a, {actual.data()}}, verify && enabled};
            tile.dispatch();
            assert(tile.calls == 1);
        }
    });
    for (auto& thread : threads) thread.join();
    // Also check untouched slots, convolution scratch and unused prefix storage.
    assert(!memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)));
}

int main(int argc, char** argv) {
    assert(argc == 2);
    bool enabled = atoi(argv[1]);
    for (int width : {2, 3, 4})
        for (int chains = 1; chains * width <= 8; ++chains)
            check(width, chains, true, enabled);
    check(2, 4, false, enabled);
    printf("carry=%d, 8 verification shapes and fresh slots passed (3 columns each)\n", enabled);
}

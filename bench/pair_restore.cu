// Check the production kernel against independent device copies. No model needed.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "../src/pair_restore.hpp"

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(rc)); std::exit(1); } } while (0)

__global__ void initialize(unsigned* p, int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) p[i] = unsigned(i) * 2654435761u;
}

__global__ void compare(const unsigned* a, const unsigned* b, int words, int* mismatch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words && a[i] != b[i]) atomicMin(mismatch, i);
}

int main() {
    constexpr int slots = 7, layers = 48, tile = 4, c = 3*10240, g = 48*128*128;
    constexpr int pool = slots*layers*(c+g), backup = tile*layers*(c+g);
    const int selected[tile] = {6, 0, 4, 1};
    float *src, *want, *got;
    int* bad;
    CHECK(cudaMalloc(&src, backup*4u));
    CHECK(cudaMalloc(&want, pool*4u));
    CHECK(cudaMalloc(&got, pool*4u));
    CHECK(cudaMalloc(&bad, sizeof(int)));
    initialize<<<backup/256,256>>>(reinterpret_cast<unsigned*>(src), backup);
    RestoreLayers dst;
    for (int j = 0; j < layers; ++j) {
        float* base = got + j*slots*(c+g);
        dst.layer[j] = {src + j*tile*(c+g), base, base + slots*c};
    }
    for (int mask = 0; mask < 16; ++mask) {
        CHECK(cudaMemset(want, 0xa5, pool*4u));
        CHECK(cudaMemset(got, 0xa5, pool*4u));
        RestoreRows rejected;
        for (int i = 0; i < tile; ++i) {
            if (!(mask & (1 << i))) continue;
            const int s = selected[i];
            rejected.add(i, s);
            for (int j = 0; j < layers; ++j) {
                const float* from = src + j*tile*(c+g);
                float* to = want + j*slots*(c+g);
                CHECK(cudaMemcpyAsync(to+s*c, from+i*c, c*4u, cudaMemcpyDeviceToDevice));
                CHECK(cudaMemcpyAsync(to+slots*c+s*g, from+tile*c+i*g, g*4u, cudaMemcpyDeviceToDevice));
            }
        }
        if (rejected.count) {
            dim3 grid(RestoreSpan::blocks, layers, rejected.count);
            restore_pairs<<<grid, RestoreSpan::threads>>>(dst, rejected);
            CHECK(cudaGetLastError());
        }
        int index = pool;
        CHECK(cudaMemcpy(bad, &index, sizeof(int), cudaMemcpyHostToDevice));
        compare<<<pool/256,256>>>(reinterpret_cast<unsigned*>(want),
                                  reinterpret_cast<unsigned*>(got), pool, bad);
        CHECK(cudaMemcpy(&index, bad, sizeof(int), cudaMemcpyDeviceToHost));
        if (index != pool) {
            std::fprintf(stderr, "mask %d mismatch at word %d\n", mask, index);
            return 1;
        }
    }
    std::printf("16 masks, %d words per mask equal\n", pool);
    CHECK(cudaFree(bad));
    CHECK(cudaFree(got));
    CHECK(cudaFree(want));
    CHECK(cudaFree(src));
}

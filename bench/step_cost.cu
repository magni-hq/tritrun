// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 bench/step_cost.cu -o cost
// ./cost MODEL.gguf [hidden.bin] > samples.csv
// Fixed 1024-token prefix, no logits. Event pairs perturb overlap, so report
// the stock (including graph replay) wall time separately from eager regions.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cmath>
struct Region { const char* label; cudaEvent_t start, end; };
static Region regions[2048];
static int count_regions;
static bool tracing;
#define TR_STEP_REGION(tag, ...) { if (tracing) { \
    if (count_regions >= 2048) abort(); \
    Region& region = regions[count_regions++]; region.label = tag; \
    CK(cudaEventRecord(region.start, st)); __VA_ARGS__; CK(cudaEventRecord(region.end, st)); \
} else { __VA_ARGS__; } }
#include "../src/engine.cu"
#include "replay_state.hpp"

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || g_prof || g_rep != 1) return 2;
    FILE* out = argc == 3 ? fopen(argv[2], "wb") : nullptr;
    if (argc == 3 && !out) return 2;
    Engine* e = static_cast<Engine*>(tr_load(argv[1], 2048, 0));
    for (auto& r : regions) { CK(cudaEventCreate(&r.start)); CK(cudaEventCreate(&r.end)); }
    int ids[128];
    for (int pos = 0; pos < 1024; pos += 128) {
        for (int j = 0; j < 128; ++j) ids[j] = 3000 + pos + j;
        e->step(ids, 128, pos, 0); e->sync(); e->commit(128, 128);
    }
    for (int j = 0; j < 128; ++j) ids[j] = 4024 + j;
    ReplayState prefix(*e);
    puts("rows,trial,mode,operation,ms");
    for (int k : {1, 8, 16, 32, 64, 128}) {
        std::vector<float> ref(k * D_MODEL), got(ref.size());
        size_t bytes = got.size() * sizeof(float);
        // Restore outside both the wall timer and the CUDA events.
        for (int i = -3; i < 15; ++i) {
            prefix.restore();
            auto t = std::chrono::steady_clock::now();
            e->step(ids, k, 1024, 0); e->sync();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count();
            if (i >= 0) printf("%d,%d,stock,step,%.6f\n", k, i, ms);
            CK(cudaMemcpy(got.data(), e->hlast, bytes, cudaMemcpyDeviceToHost));
            if (i == -3) {
                ref = got;
                for (float x : ref) if (!std::isfinite(x)) return 3;
                if (out && fwrite(ref.data(), 1, bytes, out) != bytes) return 4;
            } else if (memcmp(ref.data(), got.data(), bytes)) return 5;
        }
        tracing = g_prof = true;
        for (int i = -1; i < 9; ++i) {
            prefix.restore();
            count_regions = 0;
            e->step(ids, k, 1024, 0); e->sync();
            CK(cudaMemcpy(got.data(), e->hlast, bytes, cudaMemcpyDeviceToHost));
            if (memcmp(ref.data(), got.data(), bytes)) return 6;
            std::map<std::string,double> totals;
            for (int j = 0; j < count_regions; ++j) {
                auto& r = regions[j]; float ms;
                CK(cudaEventElapsedTime(&ms, r.start, r.end)); totals[r.label] += ms;
            }
            if (i >= 0) for (auto& pair : totals)
                printf("%d,%d,event,%s,%.6f\n", k, i, pair.first.c_str(), pair.second);
        }
        tracing = g_prof = false;
        fflush(stdout);
    }
    return out && fclose(out) ? 4 : 0;
}

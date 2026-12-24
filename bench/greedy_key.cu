// Compile with the engine's nvcc flags. No weights required.
#include "../src/engine.cu"

int main() {
    constexpr int n = 248320;
    float* scores;
    ssq_t* keys;
    CK(cudaMallocManaged(&scores, 2 * n * sizeof(float)));
    CK(cudaMallocManaged(&keys, 2 * sizeof(ssq_t)));
    LogitMasks masks{};
    const int excluded[] = {248044, 248046, 248063, 248064, 248065};
    if (!masks.rows[1].set(excluded, 5, n)) return 2;
    for (int other : {2, 32, 256, 32769, 248045}) {
        for (float top : {-0.f, -2e38f, -1.f, 1.f}) {
            for (int k = 0; k < 2; ++k) {
                keys[k] = 0;
                float* y = scores + k * n;
                std::fill(y, y + n, -3e38f);
                for (int i : excluded) y[i] = 100.f;
                y[1] = top;
                y[other] = top == 0.f ? 0.f : top;
            }
            argmax_kernel<<<dim3(128, 2), 256>>>(scores, n, n, keys, masks);
            CK(cudaDeviceSynchronize());
            if (Engine::argmax_tok(keys[0]) != excluded[0] || Engine::argmax_tok(keys[1]) != 1) {
                std::fprintf(stderr, "other=%d top=%g got %d and %d\n", other, top,
                             Engine::argmax_tok(keys[0]), Engine::argmax_tok(keys[1]));
                return 1;
            }
            // Exercise both draft reductions with two equal eligible maxima.
            for (int i : excluded) scores[i] = -3e38f;
            keys[0] = keys[1] = 0;
            argmax_parts_kernel<<<64, 256>>>(scores, 1, n, n, keys);
            argmax2_parts_kernel<<<64, 256>>>(scores, 1, n, n, keys);
            CK(cudaDeviceSynchronize());
            if (Engine::argmax_tok(keys[0]) != 1 || Engine::argmax_tok(keys[1]) != other) {
                std::fprintf(stderr, "draft other=%d top=%g got %d and %d\n", other, top,
                             Engine::argmax_tok(keys[0]), Engine::argmax_tok(keys[1]));
                return 1;
            }
        }
    }
    CK(cudaFree(keys));
    CK(cudaFree(scores));
}

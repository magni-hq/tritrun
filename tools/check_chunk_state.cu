// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 tools/check_chunk_state.cu -o check
// TR_BATCH_EXACT=1 TR_BATCH_WIDE=0 TR_KV8=0 ./check model.gguf < prompt.txt
// Input: 1024 decimal token IDs. Compares stored state, not throughput.
#include "../src/engine.cu"
#include <iostream>
#include <cstdint>

static void require_ok(bool ok, const char* why) {
    if (!ok) { fprintf(stderr, "%s\n", why); exit(2); }
}

// Read only occupied rows. The gap between heads contains unwritten cache.
template<class T>
static int compare_slots(const T* pool, int pitch, int width, int heads,
                         int end, int layer, const char* name) {
    const size_t n = size_t(width) * heads;
    std::vector<T> host(3 * n);
    CK(cudaMemcpy2D(host.data(), width * sizeof(T), pool, pitch * sizeof(T),
                    width * sizeof(T), 3 * heads, cudaMemcpyDeviceToHost));
    int count = 0;
    for (size_t i = 0; i < n; ++i) {
        T test = host[i], ref = host[n + i], repeat = host[2 * n + i];
        const T mask = sizeof(T) == 4 ? 0x7f800000u : 0x7c00u;
        if ((test & mask) == mask || (ref & mask) == mask || ref != repeat) {
            fprintf(stderr, "invalid control or nonfinite end=%d layer=%d %s index=%zu bits=%x/%x/%x\n",
                    end, layer, name, i, unsigned(test), unsigned(ref), unsigned(repeat));
            exit(2);
        }
        if (test != ref && ++count == 1)
            printf("first end=%d layer=%d %s head=%zu offset=%zu bits64=%x bits128=%x\n",
                   end, layer, name, i / width, i % width, unsigned(test), unsigned(ref));
    }
    return count;
}

int main(int argc, char** argv) {
    require_ok(argc == 2, "expected model path");
    int tokens[1024];
    for (int& t : tokens) require_ok(bool(std::cin >> t), "expected 1024 tokens");
    require_ok((std::cin >> std::ws).eof(), "extra input");
    auto* e = static_cast<Engine*>(tr_load(argv[1], 1536, 0));
    require_ok(e && e->exact_grid && !e->kv8, "requires exact batch and FP16 KV");
    require_ok(tr_batch_init(e, 3) == 0, "batch init failed");
    auto feed = [&](int slot, int start, int width) {
        int slots[128], pos[128], ids[128];
        for (int i = 0; i < width; ++i) { slots[i] = slot; pos[i] = start + i; }
        require_ok(tr_batch_step(e, width, tokens + start, slots, pos, ids, nullptr) == 0,
                   "prompt step failed");
        return ids[width - 1];
    };
    bool different = false;
    for (int end = 128; end <= 1024; end += 128) {
        int ref = feed(1, end - 128, 128);
        feed(0, end - 128, 64);
        int test = feed(0, end - 64, 64);
        require_ok(feed(2, end - 128, 128) == ref, "128-token control ID mismatch");
        CK(cudaDeviceSynchronize());
        int conv = 0, gdn = 0, key = 0, value = 0;
        for (int il = 0; il < 64; ++il) {
            const auto& y = e->batch_layers[il];
            if (y.recr) {
                constexpr int c = 3 * QKV, s = 48 * 128 * 128;
                conv += compare_slots((const uint32_t*) y.conv[0], c, c, 1, end, il, "conv");
                gdn += compare_slots((const uint32_t*) y.gdn[0], s, s, 1, end, il, "gdn");
            } else {
                key += compare_slots((const uint16_t*) y.kc, e->ctx * 256, end * 256, 4, end, il, "key");
                value += compare_slots((const uint16_t*) y.vc, e->ctx * 256, end * 256, 4, end, il, "value");
            }
        }
        printf("end=%d conv=%d gdn=%d key=%d value=%d id64=%d id128=%d\n",
               end, conv, gdn, key, value, test, ref);
        fflush(stdout);
        different |= conv || gdn || key || value || test != ref;
    }
    return different ? 1 : 0;
}

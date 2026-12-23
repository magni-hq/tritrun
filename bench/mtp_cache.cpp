// CPU test for the production cache dispatch. No weights or GPU required.
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <vector>

using half = unsigned short;
struct Probe {
    half standalone[2];
    struct { half *kc, *vc; } mtp{standalone, standalone + 1};
    half *pair_k, *pair_v;
    size_t bytes;
    int ensured = 0, calls = 0;
    const float hidden[1] = {};
    const int ids[1] = {};
    const unsigned char device[1] = {};
    int expected_slot, expected_pos, expected_n;
    bool gpu_rows;

    size_t kv_bytes() const { return bytes; }
    void kv_ensure(int n) {
        assert(expected_slot == -1 && n == expected_pos + expected_n);
        ++ensured;
    }
    void mtp_catchup_into(const float* h, const int* t, int n, int pos,
                          const unsigned char* rows, half* k, half* v) {
        assert(n > 0 && n == expected_n && pos == expected_pos && h == hidden);
        assert(t == (gpu_rows ? nullptr : ids) && rows == (gpu_rows ? device : nullptr));
        assert(mtp.kc == standalone && mtp.vc == standalone + 1);
        if (expected_slot < 0) {
            assert(ensured == 1 && k == mtp.kc && v == mtp.vc);
        } else {
            const size_t off = size_t(expected_slot) * (bytes / 2);
            assert(!ensured && k == pair_k + off && v == pair_v + off);
        }
        ++calls;
    }
#include "../src/mtp_cache.hpp"
};

int main() {
    Probe p;
    int cases = 0;
    for (size_t stride : {1088, 2048}) {
        // A small context keeps both arrays inexpensive on a CPU.
        p.bytes = 257 * stride;
        std::vector<half> slots(128 * p.bytes / sizeof(half) * 2);
        p.pair_k = slots.data();
        p.pair_v = p.pair_k + slots.size()/2;
        for (int slot = -1; slot < 128; ++slot)
        for (int n : {0, 1, 127, 128})
        for (int pos : {1, 257-n})
        for (bool gpu : {false, true}) {
            if (gpu && slot >= 0) continue;
            p.expected_slot = slot;
            p.expected_n = n;
            p.expected_pos = pos;
            p.gpu_rows = gpu;
            p.calls = p.ensured = 0;
            if (slot >= 0) p.pair_fill(slot, p.hidden, p.ids, n, pos);
            else if (gpu) p.mtp_catchup(p.hidden, nullptr, n, pos, p.device);
            else p.mtp_catchup(p.hidden, p.ids, n, pos);
            assert(p.calls == (n > 0) && p.ensured == (n > 0 && slot == -1));
            ++cases;
        }
    }
    std::printf("%d cache dispatch cases passed\n", cases);
}

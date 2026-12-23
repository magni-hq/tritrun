#include "../src/batch_plan.hpp"
#include <cassert>
#include <numeric>

int main() {
    // Quad and paired prefill may be wider than any legal mixed step.
    for (int kmax : {16, 32, 127, 128, 256, 512}) {
        assert(mixed_rows(kmax) == std::min(128, kmax));
        // Even one slot can fill a mixed step with a contiguous run.
        std::vector<int> ids(kmax), pos(kmax);
        std::iota(pos.begin(), pos.end(), 0);
        for (int k = 1; k <= kmax; ++k) {
            std::vector<int> one(1);
            int end = plan_rows(k, ids.data(), ids.data(), pos.data(), 1, kmax, one);
            assert(end == (k <= mixed_rows(kmax) ? k : -1));
        }
    }
    std::vector<int> lengths(128);
    int tokens[128] = {}, slots[128], positions[128] = {};
    std::iota(slots, slots+128, 0);
    for (int n = 1; n <= 128; ++n) {
        assert(stream_tile(slots, n) == std::min(n, 8));
        assert(stream_tile(slots, n, 128) == n);
        for (int start = 0; start + 1 < n; ++start) {
            int mixed[128];
            std::iota(mixed, mixed+n, 0);
            std::fill(mixed+start, mixed+n, start);
            assert(stream_tile(mixed, n) == (start ? std::min(start, 8) : n));
            assert(stream_tile(mixed, n, 128) == (start ? start : n));
            assert(stream_tile(mixed+start, n-start) == n-start);
        }
    }
    int runs[] = {5, 5, 2, 3, 3, 7};
    assert(stream_tile(runs, 6) == 2);
    assert(stream_tile(runs+2, 4) == 1);
    assert(stream_tile(runs+3, 3) == 2);
    auto step = [&](int n) {
        auto copy = lengths;
        int end = plan_rows(n, tokens, slots, positions, 20, 32, copy);
        if (end > 0) lengths.swap(copy);
        return end;
    };
    assert(step(128) == 1);
    assert(step(0) == -1 && step(129) == -1);
    slots[0] = 127; slots[1] = slots[2] = 3;
    positions[0] = positions[1] = 1; positions[2] = 2;
    assert(step(3) == 3);
    assert(lengths[127] == 2 && lengths[3] == 3 && lengths[0] == 1);
    positions[0] = 2; positions[1] = 3; positions[2] = 5;
    assert(step(3) == -1 && lengths[127] == 2);
    slots[2] = 127; positions[2] = 3;
    assert(step(3) == -1);
    positions[0] = 0;
    assert(step(1) == 1 && lengths[127] == 1);
    slots[1] = 127; positions[1] = 0;
    assert(step(2) == -1);
    tokens[0] = 20; assert(step(1) == -1);
    tokens[0] = -1; assert(step(1) == -1);
    tokens[0] = 0; slots[0] = 128; assert(step(1) == -1);
    slots[0] = -1; assert(step(1) == -1);
    // Keep other guards satisfied when checking a single boundary.
    slots[0] = 3; positions[0] = 1;
    assert(lengths[3] == 3 && step(1) == -1);  // no nonzero rewind
    slots[0] = 0; positions[0] = 32;
    lengths[0] = 32;
    assert(step(1) == -1);  // exactly at context limit, otherwise contiguous
    slots[0] = 3; slots[1] = 1;
    positions[0] = 3; positions[1] = 0;
    assert(step(2) == 4);  // longest sequence comes first
    assert(lengths[3] == 4 && lengths[1] == 1);
}

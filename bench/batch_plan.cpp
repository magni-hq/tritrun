#include "../src/batch_plan.hpp"
#include <cassert>
#include <numeric>

static void check_attention_rows() {
    for (int width = 16; width <= 512; ++width) {
        for (int cap = 1; cap <= 128; ++cap) {
            for (bool exact : {false, true}) {
                int tile = exact ? std::min(width, 128) : 8;
                int decode = batch_attention_rows(cap, width, false, exact, false);
                int verify = batch_attention_rows(cap, width, false, exact, true);
                assert(decode == std::min(cap, tile));
                assert(verify == std::min(4 * cap, tile));
                for (int depth = 1; depth <= 3; ++depth) {
                    int group = depth + 1;
                    for (int rows = 8; rows <= tile; rows *= 2)
                        assert(group * std::min(cap, (rows / 8) * (8 / group)) <= verify);
                }
                for (bool draft : {false, true})
                    assert(batch_attention_rows(cap, width, true, exact, draft) == std::min(width, 128));
            }
        }
    }
}

int main() {
    check_attention_rows();
    for (int width = 16; width <= 512; ++width) {
        for (int rows = 1; rows <= 512; ++rows)
            assert((rows <= batch_row_limit(width)) == (rows <= width && rows <= 128));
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
    // The next physical row is outside the request, even if its slot
    // would make the final decode look like the start of a prompt.
    int tail[] = {5, 6, 6};
    assert(stream_tile(tail, 2) == 2);
    assert(stream_tile(tail, 2, 128) == 2);
    assert(stream_tile(tail, 3) == 1);
    // Isolate each bound with otherwise valid inputs and real storage.
    int many[129] = {}, consecutive[129];
    std::iota(consecutive, consecutive + 129, 0);
    std::vector<int> capacity(128);
    assert(plan_rows(129, many, many, consecutive, 20, 129, capacity) == -1);
    capacity.resize(129);
    assert(plan_rows(1, many, many, many, 20, 129, capacity) == -1);
    capacity.resize(1);
    int invalid = 1;
    assert(plan_rows(1, many, &invalid, many, 20, 129, capacity) == -1);
    assert(plan_rows(1, nullptr, many, many, 20, 129, capacity) == -1);
    assert(plan_rows(1, many, nullptr, many, 20, 129, capacity) == -1);
    assert(plan_rows(1, many, many, nullptr, 20, 129, capacity) == -1);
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

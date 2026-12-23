#include "../src/batch_plan.hpp"
#include <cassert>
#include <numeric>

// Reproduce the two layer sizes, including scratch large enough only for
// convolution. Record the exact byte spans submitted to the stream.
static void check_prompt_zero() {
    constexpr std::size_t conv = 30720, state = 786432;
    static float scratch[state + 1], history[2 * conv], memory[2 * state];
    const char* key = "TR_BATCH_ZERO_INPUT";
    const char* flags[] = {nullptr, "", "0", "1", "2", "1invalid", "01"};
    const std::size_t sizes[] = {0, conv - 1, conv, conv + 1, state - 1, state, state + 1};
    for (auto flag : flags) {
        int rc = flag ? setenv(key, flag, 1) : unsetenv(key);
        assert(rc == 0);
        for (auto capacity : sizes) for (int pos : {0, 1, 128}) for (int cur : {0, 1}) {
            int calls = 0;
            const bool share = pos == 0 && flag == flags[3] && capacity >= state;
            auto clear = [&](float* dst, std::size_t bytes) {
                assert(pos == 0);
                if (share) {
                    assert(calls == 0 && dst == scratch && bytes == 3145728);
                } else if (calls == 0) {
                    assert(dst == history + conv && bytes == 122880);
                } else {
                    assert(calls == 1 && dst == memory + state && bytes == 3145728);
                }
                ++calls;
            };
            float* zero = prompt_zero(pos, scratch, capacity, conv, state, clear);
            assert(zero == (share ? scratch : nullptr));
            float* c[] = {history, nullptr};
            float* g[] = {memory, nullptr};
            prepare_prompt_state(c, cur, 1, conv, pos == 0, zero, clear);
            prepare_prompt_state(g, cur, 1, state, pos == 0, zero, clear);
            assert(c[cur] == (share ? scratch : history + conv));
            assert(g[cur] == (share ? scratch : memory + state));
            assert(c[cur ^ 1] == history + conv && g[cur ^ 1] == memory + state);
            assert(calls == (pos ? 0 : share ? 1 : 2));
        }
    }
    int rc = setenv(key, "1", 1);
    assert(rc == 0);
    auto reject = [](float*, std::size_t) { assert(false); };
    auto missing = prompt_zero(0, nullptr, state, conv, state, reject);
    auto short_span = prompt_zero(0, scratch, conv, state, conv, reject);
    assert(!missing && !short_span);
    unsetenv(key);
}

int main() {
    check_prompt_zero();
    // Exercise both active copies, reuse after a mixed batch, and the
    // in-place fallback when attention scratch is too small.
    for (int cur : {0, 1}) for (bool fresh : {false, true}) for (bool share : {false, true}) {
        float zero[8] = {};
        for (int stride : {3, 8}) for (int slot : {0, 7, 127}) {
            std::vector<float> pool(128 * stride, 17.f);
            float* copies[] = {pool.data(), nullptr};
            bool clear = prompt_state(copies, cur, slot, stride, fresh, share ? zero : nullptr);
            assert(clear == (fresh && !share));
            if (clear) std::fill_n(copies[cur], stride, 0.f);
            for (int j = 0; j < stride; ++j) {
                assert(copies[cur][j] == (fresh ? 0.f : 17.f));
                copies[cur ^ 1][j] = 9.f;
            }
            for (int i = 0; i < 128 * stride; ++i)
                assert(pool[i] == (i / stride == slot ? 9.f : 17.f));
            for (float v : zero) assert(v == 0.f);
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

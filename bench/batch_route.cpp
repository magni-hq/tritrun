// CPU regression for two engines loaded from the same library.
#include "../src/batch_plan.hpp"
#include <cassert>
#include <cstdlib>

struct Stub {
    static constexpr int KMAX = 128, kmax = KMAX, ctx = 1024, n_vocab = 100;
    std::vector<int> lengths = std::vector<int>(11), pair_lengths;
    // Negative widths denote a contiguous prompt.
    std::vector<int> calls;
    bool expect_last = false;
    bool mma_ok(int) const { return true; }
    void batch_forward(int k, const int*, const int*, const int*, int*, float*,
                       int, bool prompt, bool last) {
        assert(last == expect_last);
        calls.push_back(prompt ? -k : k);
    }

#include "../src/batch_route.hpp"

    void check(std::vector<int> expected) {
        int tokens[12] = {}, next[12];
        int slots[] = {0,1,2,3,4,5,6,7,8,9,9,10};
        int pos[] = {0,0,0,0,0,0,0,0,0,0,1,0};
        calls.clear();
        assert(batch_step(12, tokens, slots, pos, next, nullptr) == 0);
        assert(calls == expected);
        calls.clear();
        expect_last = true;
        assert(batch_step(2, tokens, slots + 9, pos + 9, next, nullptr, true) == 0);
        assert(calls == std::vector<int>{-2});
        expect_last = false;
    }
};

int main(int argc, char**) {
    Stub exact, wide, narrow;
    setenv("TR_BATCH_EXACT", "1", 1);
    unsetenv("TR_BATCH_WIDE");
    exact.configure_batch_route();
    setenv("TR_BATCH_WIDE", "1", 1);
    wide.configure_batch_route();
    unsetenv("TR_BATCH_EXACT");
    unsetenv("TR_BATCH_WIDE");
    narrow.configure_batch_route();
    if (argc > 1) {
        setenv("TR_BATCH_WIDE", "1", 1);
        wide.check({12});
    }
    exact.check({9,-2,1});
    wide.check({12});
    narrow.check({8,1,-2,1});
    exact.check({9,-2,1});
}

// CPU regression for two engines loaded from the same library.
#include "../src/batch_plan.hpp"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <string>

struct Stub {
    static constexpr int KMAX = 128, ctx = 1024, n_vocab = 100;
    int kmax = KMAX;
    std::vector<int> lengths = std::vector<int>(11), pair_lengths;
    // Negative widths denote a contiguous prompt.
    std::vector<int> calls;
    bool expect_last = false;
    bool capable = true;
    bool mma_ok(int width) const { assert(width == 8); return capable; }
    void batch_forward(int k, const int*, const int*, const int*, int*, float*,
                       int, bool prompt, bool last) {
        assert(last == expect_last);
        assert(prompt || k <= batch_attention_rows());
        calls.push_back(prompt ? -k : k);
    }

#include "../src/batch_route.hpp"

#include "../src/chain_grid.hpp"

    void check_storage(bool full, bool exact) {
        for (kmax = 16; kmax <= KMAX; ++kmax) {
            const int bound = full ? kmax : 8;
            assert(batch_attention_rows() == bound);
            for (int rows = 8; rows <= KMAX; rows *= 2) {
                bool ok = configure_chain_grid(std::to_string(rows).c_str(), KMAX);
                assert(ok == (rows == 8 || (exact && rows <= kmax)));
                if (ok) {
                    for (int width = 2; width <= 4; ++width)
                        assert(width * chain_streams(width) <= bound);
                }
            }
            int tokens[KMAX] = {}, next[KMAX], slots[KMAX], pos[KMAX] = {};
            lengths.assign(KMAX, 0);
            pair_lengths.clear();
            for (int i = 0; i < kmax; ++i) slots[i] = i;
            calls.clear();
            assert(batch_step(kmax, tokens, slots, pos, next, nullptr) == 0);
            assert(*std::max_element(calls.begin(), calls.end()) == bound);
            for (int i = 0; i < kmax; ++i) {
                slots[i] = 0;
                pos[i] = i;
            }
            calls.clear();
            assert(batch_step(kmax, tokens, slots, pos, next, nullptr) == 0);
            assert(calls == std::vector<int>{batch_wide ? kmax : -kmax});
        }
        kmax = KMAX;
    }

    void check(std::vector<int> expected) {
        int tokens[12] = {}, next[12];
        int slots[] = {0,1,2,3,4,5,6,7,8,9,9,10};
        int pos[] = {0,0,0,0,0,0,0,0,0,0,1,0};
        calls.clear();
        // A rejected step must leave the existing sequence and pair state intact.
        lengths.assign(11, 3);
        pair_lengths.assign(11, 2);
        kmax = 11;
        assert(batch_step(12, tokens, slots, pos, next, nullptr) == -1);
        assert(calls.empty());
        assert(lengths == std::vector<int>(11, 3));
        assert(pair_lengths == std::vector<int>(11, 2));
        kmax = 12;
        assert(batch_step(12, tokens, slots, pos, next, nullptr) == 0);
        assert(calls == expected);
        std::vector<int> committed(11, 1);
        committed[9] = 2;
        assert(lengths == committed);
        assert(pair_lengths == std::vector<int>(11, 0));
        pair_lengths.assign(11, 2);
        pos[9] = 2;
        pos[10] = 3;
        calls.clear();
        expect_last = true;
        assert(batch_step(2, tokens, slots + 9, pos + 9, next, nullptr, true) == 0);
        assert(calls == std::vector<int>{-2});
        committed[9] = 4;
        assert(lengths == committed);
        std::vector<int> remaining(11, 2);
        remaining[9] = 0;
        assert(pair_lengths == remaining);
        expect_last = false;
    }
};

int main() {
    // Load every combination before stepping any engine. Change the ambient
    // setting again before dispatch to catch first-use or shared state.
    const char* values[] = {nullptr, "0", "1"};
    Stub engines[3][3][2];
    for (int e = 0; e < 3; ++e) {
        if (e) setenv("TR_BATCH_EXACT", values[e], 1);
        else unsetenv("TR_BATCH_EXACT");
        for (int w = 0; w < 3; ++w) {
            if (w) setenv("TR_BATCH_WIDE", values[w], 1);
            else unsetenv("TR_BATCH_WIDE");
            for (int m = 0; m < 2; ++m) {
                Stub& engine = engines[e][w][m];
                engine.capable = m;
                engine.configure_batch_route();
                assert(engine.batch_wide == (w == 2));
                assert(engine.exact_grid == (e == 2 && w != 2 && m == 1));
            }
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        setenv("TR_BATCH_WIDE", pass ? "0" : "1", 1);
        setenv("TR_BATCH_EXACT", pass ? "1" : "0", 1);
        for (int e = 0; e < 3; ++e)
            for (int i = 0; i < 3; ++i)
                for (int m = 0; m < 2; ++m) {
                    int w = pass ? 2 - i : i;
                    Stub& engine = engines[e][w][m];
                    engine.check_storage(w == 2 || (e == 2 && m), e == 2 && w != 2 && m);
                    if (w == 2) engine.check({12});
                    else if (e == 2 && m) engine.check({9,-2,1});
                    else engine.check({8,1,-2,1});
                }
    }
}

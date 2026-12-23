// c++ -std=c++17 bench/pair_fill.cpp -o /tmp/pair_fill && /tmp/pair_fill
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <tuple>
#include <vector>

struct Test {
    static constexpr int D_MODEL = 3, pair_width = 4;
    float hlast[8*D_MODEL], pair_work[4*D_MODEL], projection[4*2048];
    int calls = 0;
    using Row = std::tuple<int,int,int,int>;
    std::vector<Row> writes;
    void pair_copy(float* dst, const float* src) {
        std::copy_n(src, D_MODEL, dst);
    }
    void pair_fill(int slot, const float* h, const int* id, int n, int pos) {
        assert(n == 1);
        writes.emplace_back(slot, pos, *id, int(h[2]));
        ++calls;
    }
    const float* mtp_project_kv(const float* h, const int* ids, int n, const unsigned char*) {
        assert(n >= 2 && n <= pair_width);
        ++calls;
        for (int j = 0; j < n; ++j) {
            projection[j*2048] = ids[j];
            projection[j*2048+2047] = h[j*D_MODEL+2];
        }
        return projection;
    }
    void pair_store_kv(const float* kv, int slot, int pos) {
        writes.emplace_back(slot, pos, int(kv[0]), int(kv[2047]));
    }
#include "../src/pair_fill.hpp"
};

int main() {
    int slots[] = {0, 3, 42, 127}, cases = 0;
    const int tokens[] = {17, 0, 51, 17}, pos[] = {1024, 99, 32768, 512};
    do {
        for (int n = 1; n <= 4; ++n) for (int mask = 0; mask < (1<<n); ++mask) {
            Test t{};
            for (int j = 0; j < 8*t.D_MODEL; ++j) t.hlast[j] = j;
            int verified[8] = {};
            std::vector<Test::Row> expected;
            for (int i = 0; i < n; ++i) {
                verified[2*i+1] = tokens[i];
                verified[2*i] = tokens[i] + !(mask & (1<<i));
                if (mask & (1<<i))
                    expected.emplace_back(slots[i], pos[i]+1, tokens[i], 2*i*t.D_MODEL+2);
            }
            t.pair_fill_accepted(n, tokens, verified, slots, pos);
            assert(t.writes == expected && t.calls == (mask != 0));
            ++cases;
        }
    } while (std::next_permutation(slots, slots+4));
    std::printf("%d catch-up cases passed\n", cases);
}

// g++ -O2 -std=c++17 bench/attention_tail.cpp -o check && ./check
#include "../src/attention_tail.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>

static void verify(const std::vector<int>& p, int span) {
    int rows = p.size(), full = *std::max_element(p.begin(),p.end()) / span + 1;
    auto t = attention_tail(p.data(), rows, span);
    // Compute the expected plan from sorted live split counts. Coverage alone
    // cannot detect unused planes or unnecessary rectangular fallbacks.
    std::vector<int> counts;
    for (int pos : p) counts.push_back(pos / span + 1);
    std::sort(counts.begin(), counts.end());
    int second = rows > 1 ? counts[rows-2] : full;
    int planes = (full + second - 1) / second;
    int depth = rows - 1 + planes;
    bool packed = depth <= 65535 && 1LL * depth * second < 1LL * rows * full;
    assert(t.extra == (packed ? planes - 1 : 0));
    if (packed) {
        assert(t.height == second);
        assert(t.row == std::max_element(p.begin(), p.end()) - p.begin());
    }
    int height = t.extra ? t.height : full;
    assert(height > 0 && rows + t.extra <= 65535);
    if (t.extra) assert((rows + t.extra)*height < rows*full);
    std::vector<int> hits(rows*full);
    for (int z = 0; z < rows+t.extra; ++z) {
        for (int y = 0; y < height; ++y) {
            int split = y;
            int r = attention_row(z, rows, height, t.row, split);
            assert(r >= 0 && r < rows && split >= 0);
            if (split*span > p[r]) continue;
            assert(split < full && hits[r*full+split] == 0);
            ++hits[r*full+split];
        }
    }
    for (int i = 0; i < rows; ++i)
        for (int s = 0; s < full; ++s)
            assert(hits[i*full+s] == (s*span <= p[i]));
}

int main() {
    std::mt19937 rng(1234);
    for (int span : {32,64,128,1024}) {
        for (int n = 1; n <= 128; ++n) {
            std::vector<int> p(n);
            for (int& v : p) v = rng() % (span*8);
            verify(p,span);
            for (int r = 0; r < n; ++r) {
                int saved = p[r];
                p[r] = 63*span + (r%3)-1;
                assert(n == 1 || attention_tail(p.data(),n,span).extra > 0);
                verify(p,span);
                p[r] = saved;
            }
            std::fill(p.begin(),p.end(),span);
            assert(!attention_tail(p.data(),n,span).extra);
            verify(p,span);
        }
    }
    verify({0, 63, 127}, 32);  // Exactly two planes cover the longest row.
    verify({63, 95}, 32);      // Equal block counts keep the rectangle.
    verify({0, 65534*32-1}, 32);  // Grid depth 65535 is legal.
    verify({0, 65535*32-1}, 32);  // Grid depth 65536 must fall back.
    std::cout << "PASS all widths and longest rows, ties, split boundaries and grid limit\n";
}

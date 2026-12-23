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
    assert(!attention_tail(std::vector<int>{0,65535*32-1}.data(),2,32).extra);
    std::cout << "PASS all widths and longest rows, ties, split boundaries and grid limit\n";
}

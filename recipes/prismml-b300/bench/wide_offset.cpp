// c++ -std=c++17 bench/wide_offset.cpp -o /tmp/check_offsets && /tmp/check_offsets
#include <cassert>
#include <cstdio>
#define __host__
#define __device__
#include "../src/wide_offset.hpp"

template<int Width, int Tile>
void check() {
    bool seen[Width * 35 / 4] = {};
    for (int first = 0; first < Width; first += Tile) {
        int i = 0;
        auto expect = [&](int offset) {
            int got = wide_offset<Width, Tile>(i++, first);
            assert(got == offset && !seen[got]);
            seen[got] = true;
        };
        for (int sub = 0; sub < 4; ++sub)
            for (int k = first; k < first + Tile; ++k)
                for (int half = 0; half < 2; ++half)
                    expect((sub * Width + k) * 2 + half);
        for (int k = first; k < first + Tile; k += 2) expect(8 * Width + k / 2);
        for (int k = first; k < first + Tile; k += 4) expect((34 * Width + k) / 4);
    }
    for (bool used : seen) assert(used);
}

int main() {
    check<128, 32>(); check<128, 64>(); check<128, 128>();
    check<256, 32>(); check<256, 64>(); check<256, 128>();
    check<512, 32>(); check<512, 64>(); check<512, 128>();
    puts("All nine wide layouts cover every activation piece exactly once.");
}

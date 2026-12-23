// c++ -std=c++17 -O2 bench/probe_history.cpp && ./a.out
#include "../src/batch_plan.hpp"
#include "../src/probe_history.hpp"
#include <cassert>
#include <numeric>
#include <random>

int main() {
    constexpr int capacity = 128, width = 5120 / 4;
    std::vector<int> slots(capacity), live(capacity * width), target(live), previous(live);
    std::iota(slots.begin(), slots.end(), 0);
    std::iota(live.begin(), live.end(), 0);
    std::mt19937 rng(4321);
    for (int n = 1; n <= capacity; ++n) {
        std::shuffle(slots.begin(), slots.end(), rng);
        std::iota(target.begin(), target.end(), n * capacity * width);
        for (int limit : {8, capacity}) {
            auto expected = live;
            for (int base = 0; base < n; base += limit) {
                int k = std::min(n - base, limit);
                assert(stream_tile(slots.data() + base, k, limit) == k);
                for (int i = 0; i < k; ++i) {
                    int slot = slots[base + i];
                    for (int j = 0; j < width; ++j) {
                        int ix = slot * width + j, old = live[ix];
                        probe_exchange<width>(i, j, slots.data() + base, live.data(),
                                              target.data() + base * width, previous.data());
                        assert(previous[i * width + j] == old);
                        expected[ix] = target[(base + i) * width + j];
                    }
                }
            }
            assert(live == expected);
            std::iota(live.begin(), live.end(), 0);
        }
    }
}

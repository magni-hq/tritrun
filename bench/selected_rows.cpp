#include "../src/batch_plan.hpp"
#include <cassert>
#include <random>

int main() {
    std::mt19937 rng(11);
    for (int n = 1; n <= 128; ++n) {
        for (int trial = 0; trial < 128; ++trial) {
            std::vector<int> indices, got;
            for (int i = 0; i < n; ++i)
                if (trial == 0 || (trial == 1 ? i == n-1 : rng() % 3 == 0))
                    indices.push_back(i);
            SelectedRows plan{indices.data(), (int) indices.size()};
            assert(plan.valid(n) == !indices.empty());
            for (int base = 0; base < n;) {
                int size = std::min(n - base, 1 + int(rng() % 16));
                plan.tile(base, size, [&](int src, int dst, int count) {
                    assert(src >= 0 && count > 0 && src + count <= size);
                    assert(dst == (int) got.size());
                    for (int j = 0; j < count; ++j) got.push_back(base + src + j);
                });
                base += size;
            }
            assert(got == indices);
        }
    }
    for (auto rows : std::vector<std::vector<int>>{{-1}, {2}, {0,0}, {1,0}, {0,1,2}}) {
        SelectedRows plan{rows.data(), (int) rows.size()};
        assert(!plan.valid(2));
    }
}

#include <cassert>
static constexpr int KLOG = 8;
#include "../src/batch_mask.hpp"

int main() {
    BatchEog masks[128] = {};
    int ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    auto& m = masks[127];
    assert(m.set(ids, 8, 9));
    int duplicate[] = {8, 8}, negative = -1, high = 9;
    assert(!m.set(ids, 9, 10));
    assert(!m.set(ids, 8, 8));
    assert(!m.set(duplicate, 2, 9));
    assert(!m.set(&negative, 1, 9));
    assert(!m.set(&high, 1, 9));
    assert(!m.set(nullptr, 1, 9));
    assert(!m.set(nullptr, -1, 9));
    int slots[] = {127, 0, 127, 127, 127, 1, 1, 1};
    for (int n = 1; n <= KLOG; ++n) {
        auto tile = gather_masks(masks, slots, n);
        for (int i = 0; i < KLOG; ++i)
            for (int id = 0; id < 9; ++id)
                assert(tile.rows[i].excludes(id) == (i < n && slots[i] == 127 && id < 8));
    }
    assert(!gather_masks(masks, nullptr, 1).rows[0].excludes(0));
    assert(m.set(nullptr, 0, 9));
    assert(!gather_masks(masks, slots, 1).rows[0].excludes(0));
}

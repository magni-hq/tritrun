// Grader test (l.158846): BatchEog::set refuses a negative count and a ninth id even when every value is valid.
#include <cassert>
static constexpr int KLOG = 8;
#include "../src/batch_mask.hpp"

int main() {
    BatchEog m = {};
    int nine[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    assert(!m.set(nine, -1, 10));                 // valid pointer, n = -1
    assert(!m.set(nine, 9, 10));                  // nine distinct in-vocab ids
    assert(m.count == 0 && !m.excludes(0));       // a refused set leaves the mask untouched
    assert(m.set(nine, 8, 10) && m.count == 8 && m.excludes(7) && !m.excludes(8));
    assert(!m.set(nine, 9, 10) && m.count == 8);  // a refusal keeps the earlier mask
}

// Host check of every restore interval against the two original per-layer copies.
#include "../src/pair_restore.hpp"
#include <cassert>
#include <cstdio>

int main() {
    constexpr int history = 3*10240, matrix = 48*128*128;
    static_assert(RestoreLayers::count == 48 && RestoreRows::width == 4);
    static_assert(RestoreSpan::blocks * RestoreSpan::words == history + matrix);
    static_assert(sizeof(RestoreLayers) + sizeof(RestoreRows) <= 4096);
    int tiles = 0, rows = 0;
    for (int first = 0; first < 128; ++first) {
        for (int n = 1; n <= 4; ++n) {
            for (int mask = 0; mask < (1 << n); ++mask) {
                ++tiles;
                RestoreRows rejects;
                for (int i = 0; i < n; ++i)
                    if (mask & (1 << i)) rejects.add(i, (first + 43*i) % 128);
                int index = 0;
                for (int i = 0; i < n; ++i) {
                    if (!(mask & (1 << i))) continue;
                    assert(index < rejects.count);
                    const auto r = rejects.row[index++];
                    const int slot = (first + 43*i) % 128;
                    ++rows;
                    for (int b = 0; b < RestoreSpan::blocks; ++b) {
                        const auto span = RestoreSpan::locate(r, b);
                        const int offset = b * RestoreSpan::words;
                        const bool gdn = offset >= history;
                        const int width = gdn ? matrix : history;
                        const int local = offset - (gdn ? history : 0);
                        assert(span.matrix == gdn && local + RestoreSpan::words <= width);
                        assert(span.src == (gdn ? 4*history : 0) + i*width + local);
                        assert(span.dst == slot*width + local);
                        assert(span.src % 4 == 0 && span.dst % 4 == 0);
                    }
                }
                assert(index == rejects.count);
            }
        }
    }
    std::printf("%d tiles, %d rows, %d intervals passed\n", tiles, rows, rows * RestoreSpan::blocks);
}

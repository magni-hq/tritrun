// c++ -std=c++17 bench/draft_stats.cpp -o /tmp/draft_stats && /tmp/draft_stats
#include "../src/draft_stats.hpp"
#include <cassert>

int main() {
    for (int mma = -1; mma <= 9; ++mma)
    for (int chain = 0; chain <= 7; ++chain)
    for (int remaining = 1; remaining <= 10; ++remaining) {
        auto rows = [=](int k) {
            return k <= 4 || (mma > 0 && k >= mma && k <= 8) ? k : 1;
        };
        const int width = DraftStats::bounded(chain, remaining, rows);
        assert(width >= 0 && width <= chain && width < remaining);
        assert(rows(width + 1) == width + 1);
        for (int d = width + 1; d <= chain && d < remaining; ++d)
            assert(rows(d + 1) != d + 1);
        if (mma == 6 && chain == 5 && remaining == 5) assert(width == 3);
    }
    const int tokens[] = {4, 5, 6};
    for (int chain = 0; chain <= 3; ++chain)
    for (int leaves = 0; leaves <= chain; ++leaves)
    for (int matches = 0; matches <= chain; ++matches)
    for (int limit = 1; limit <= 4; ++limit)
    for (int eos = 4; eos <= 7; ++eos) {
        DraftStats counts;
        int width = DraftStats::bounded(chain, limit, [](int k) { return k; });
        assert(width <= chain && width < limit && (width == chain || width == limit - 1));
        int output[] = {3, -1, -1, -1, -1}, size = 1;
        bool done = counts.emit(chain, leaves, tokens, matches, output, size, limit,
                                [=](int token) { return token == eos; });
        assert(counts.proposed == chain + leaves);
        int expected = 0;
        while (expected < matches && expected + 1 < limit && 4 + expected <= eos) ++expected;
        assert(counts.accepted == expected && size == 1 + expected);
        assert(done == (output[size - 1] == eos));
        assert(output[size] == -1);
        for (int i = 0; i < size; ++i) assert(output[i] == i + 3);
    }
}

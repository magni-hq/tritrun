#pragma once
#include <algorithm>

namespace tritrun {
template<int N> struct History {
    double tokens[N] = {}, seconds[N] = {}, rounds[N] = {};
    void decay(double factor) {
        for (int i = 0; i < N; ++i) {
            tokens[i] *= factor;
            seconds[i] *= factor;
            rounds[i] *= factor;
        }
    }
};
inline int tail(int drafts, int remaining, bool allow_plain) {
    // One verified token is guaranteed even if every draft misses.
    return std::min(drafts, std::max(allow_plain ? 0 : 1, remaining - 1));
}
}

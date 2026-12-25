#pragma once
#include <cstdlib>

// Single-entry cache. Avoid instantiating graphs for transient scheduler widths.
struct BatchReplay {
    int width = 0, parts = 0, state = 0, seen = 0;
    enum Action { eager, capture, launch };
    Action select(int k, int splits, int cur, bool ready) {
        if (width != k || parts != splits || state != cur) {
            width = k;
            parts = splits;
            state = cur;
            seen = 1;
            return eager;
        }
        if (seen < 3) return ++seen == 3 ? capture : eager;
        return ready ? launch : eager;
    }
    static bool enabled() {
        const char* v = std::getenv("TR_BATCH_GRAPH");
        return v && v[0] == '1' && !v[1];
    }
};

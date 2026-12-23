#pragma once
#include <algorithm>
#include <vector>

// Validate before touching the device. The caller only commits updated lengths
// after the step completes. A slot may appear in one contiguous run.
inline int plan_rows(int n, const int* tokens, const int* slots, const int* positions,
                     int vocab, int ctx, std::vector<int>& updated) {
    bool seen[128] = {};
    int end = 0;
    if (!tokens || !slots || !positions || n < 1 || n > 128 || updated.size() > 128) return -1;
    for (int i = 0; i < n; ++i) {
        int s = slots[i], p = positions[i];
        if (s < 0 || s >= (int) updated.size() || p < 0 || p >= ctx ||
            tokens[i] < 0 || tokens[i] >= vocab) return -1;
        if (seen[s] && (slots[i-1] != s || p == 0)) return -1;
        if (p && p != updated[s]) return -1;
        seen[s] = true;
        updated[s] = p + 1;
        end = std::max(end, p + 1);
    }
    return end;
}

// Called only after plan_rows. A prompt must keep the width used in isolation.
// Group adjacent independent decode rows without splitting any prompt.
inline int stream_tile(const int* slots, int n, int decode_width = 8) {
    int k = 1;
    while (k < n && slots[k] == slots[0]) ++k;
    if (k > 1) return k;
    while (k < n && k < decode_width && (k + 1 == n || slots[k] != slots[k + 1])) ++k;
    return k;
}

// Absolute batch indices in ascending order. Each copy stays within the
// current head tile, even if a run spans multiple projection or stream tiles.
struct SelectedRows {
    const int* rows;
    int count;
    int copied = 0;

    bool valid(int total) const {
        if (!rows || count < 1 || count > total || total > 128) return false;
        for (int i = 0; i < count; ++i)
            if (rows[i] < 0 || rows[i] >= total || (i && rows[i] <= rows[i-1])) return false;
        return true;
    }

    template<class Copy>
    void tile(int base, int size, Copy copy) {
        while (copied < count && rows[copied] < base + size) {
            const int first = copied++;
            while (copied < count && rows[copied] < base + size &&
                   rows[copied] == rows[copied-1] + 1) ++copied;
            copy(rows[first] - base, first, copied - first);
        }
    }
};

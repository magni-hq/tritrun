#pragma once
#include <algorithm>
#include <vector>

// Grouped prefill runs multiple chunks through the prompt kernels. Only mixed
// steps use batch attention scratch and exact decode partitions.
inline int batch_row_limit(int kmax) { return std::min(kmax, 128); }

// Single-slot prompt runs bypass mixed attention. Decode takes one row per
// slot and verification takes at most four. Wide mode can mix prompt rows.
inline int batch_attention_rows(int capacity, int kmax, bool wide, bool exact, bool draft) {
    const int limit = batch_row_limit(kmax);
    if (wide) return limit;
    const int tile = exact ? limit : std::min(limit, 8);
    return std::min(tile, capacity * (draft ? 4 : 1));
}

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

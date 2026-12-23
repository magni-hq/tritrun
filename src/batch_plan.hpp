#pragma once
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <cstring>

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

// A prompt reads copy cur and writes cur^1. Only the input can be shared.
// Return true when the caller must clear the destination before reading it.
inline bool prompt_state(float* (&copies)[2], int cur, int slot, std::size_t stride,
                         bool fresh, float* zero) {
    float* dst = copies[0] + slot * stride;
    copies[cur ^ 1] = dst;
    copies[cur] = fresh && zero ? zero : dst;
    return fresh && !zero;
}

// The single-prompt path leaves batch attention scratch idle. Clear once
// on the caller's stream before any layer reads the shared input.
template<class Clear>
inline float* prompt_zero(int position, float* scratch, std::size_t capacity,
                          std::size_t conv, std::size_t state, Clear clear) {
    if (position != 0) return nullptr;
    const char* flag = std::getenv("TR_BATCH_ZERO_INPUT");
    const auto words = std::max(conv, state);
    if (!flag || std::strcmp(flag, "1") != 0 || !scratch || capacity < words)
        return nullptr;
    clear(scratch, words * sizeof(float));
    return scratch;
}

template<class Clear>
inline void prepare_prompt_state(float* (&copies)[2], int cur, int slot,
                                 std::size_t stride, bool fresh, float* zero, Clear clear) {
    if (prompt_state(copies, cur, slot, stride, fresh, zero))
        clear(copies[cur], stride * sizeof(float));
}

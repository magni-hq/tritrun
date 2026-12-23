#pragma once

// Keep the row stride and reduction order. Only the longest row can have
// live splits beyond the second longest. Put those in extra grid planes.
struct AttentionTail {
    int row = 0, height = 0, extra = 0;
};

inline AttentionTail attention_tail(const int* positions, int rows, int span) {
    if (rows < 2) return {};
    int top = -1, second = -1, index = 0;
    for (int i = 0; i < rows; ++i) {
        int p = positions[i];
        if (p > top) { second = top; top = p; index = i; }
        else if (p > second) second = p;
    }
    int height = second / span + 1, full = top / span + 1;
    int extra = (full - 1) / height;
    if (!extra || rows + extra > 65535 ||
        (long long)(rows + extra) * height >= (long long)rows * full) return {};
    return {index, height, extra};
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline int attention_row(int plane, int rows, int height, int longest, int& split) {
    if (plane < rows) return plane;
    split += (plane - rows + 1) * height;
    return longest;
}

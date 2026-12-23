#pragma once

// A contiguous prompt suffix in slot zero follows one row per decode slot.
// Callers validate 1 <= prompt <= rows <= 128 and ctx >= rows for distinct, ctx >= 256 otherwise.
inline void attention_inputs(int rows, int ctx, int prompt, bool distinct,
                             int* slots, int* positions) {
    const int singles = rows - prompt;
    const int edges[] = {0, 1, 31, 32, 33, 127, 255};
    for (int r = 0; r < rows; ++r) {
        if (r >= singles) {
            slots[r] = 0;
            positions[r] = ctx - rows + r;
        } else {
            slots[r] = singles - r;
            // Spread singles over the prefix, excluding all prompt positions.
            // Keep the original timing inputs available for comparisons.
            positions[r] = distinct ? r * (ctx - prompt - 1LL) / (singles > 1 ? singles - 1 : 1)
                                   : (rows == 8 ? edges[r] : ctx - 1 - r);
        }
    }
}

// One new request admitted every eight steps, oldest first. Reproduce
// position spacing only. Slot IDs are dense and histories are synthetic.
inline bool attention_staggered(int rows, int live, int* slots, int* positions) {
    if (rows < 1 || rows > 128 || live <= 8 * (rows - 1)) return false;
    for (int r = 0; r < rows; ++r) {
        slots[r] = r;
        positions[r] = live - 1 - 8 * r;
    }
    return true;
}

// Single decodes stride by the allocated split count. Batch scratch uses
// only the live splits, with all values followed by all (max, sum) pairs.
// The callback copies a rectangle with pitches and width in floats.
template<class Copy>
void attention_prefix(float* dst, const float* src, int rows, int live_splits,
                      int capacity, Copy copy) {
    const int heads = rows * 24;
    copy(dst, live_splits * 256, src, capacity * 256, live_splits * 256, heads);
    copy(dst + heads * live_splits * 256, live_splits * 2,
         src + heads * capacity * 256, capacity * 2, live_splits * 2, heads);
}

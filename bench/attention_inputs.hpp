#pragma once

// A contiguous prompt suffix in slot zero follows one row per decode slot.
// Callers validate 1 <= prompt <= rows <= 128 and ctx >= 256.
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

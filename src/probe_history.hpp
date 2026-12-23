#pragma once

// Each slot occurs exactly once in a probe. Save its old hidden for
// the shifted draft projection while installing the new target hidden.
template<int Width, class Word>
#ifdef __CUDACC__
__host__ __device__
#endif
inline void probe_exchange(int row, int col, const int* slots,
                           Word* history, const Word* target, Word* previous) {
    const int packed = row * Width + col;
    const int live = slots[row] * Width + col;
    previous[packed] = history[live];
    history[live] = target[packed];
}

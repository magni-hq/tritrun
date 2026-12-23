#pragma once

// One uint4 holds half a record, two accumulator starts, or four scales.
template<int Width, int Tile>
__host__ __device__ constexpr int wide_offset(int i, int first) {
    constexpr int records = 8 * Tile;
    if (i < records)
        return (i / (2 * Tile)) * 2 * Width + first * 2 + i % (2 * Tile);
    if (i < records + Tile / 2)
        return 8 * Width + first / 2 + i - records;
    return 8 * Width + Width / 2 + first / 4 + i - records - Tile / 2;
}

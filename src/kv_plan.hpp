#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace kv_plan {
constexpr int step = 4096;

inline bool eligible(int ctx, bool full, bool partial) {
    return !full && ctx > step && (ctx % step == 0 || (partial && ctx > 2 * step));
}

// Each head starts at its exact logical offset. Two heads can share a
// granule. Round only the reservation and the ends of the mapped ranges.
inline std::vector<char> pages(std::size_t ctx, bool kv8, std::size_t want,
                              std::size_t gran, std::size_t count) {
    std::vector<char> need(count);
    if (!want) return need;
    const auto mark = [&](std::size_t offset, std::size_t stride) {
        const auto end = (offset + want * stride + gran - 1) / gran;
        std::fill(need.begin() + offset / gran, need.begin() + end, 1);
    };
    for (std::size_t h = 0; h < 4; ++h) {
        const std::size_t width = kv8 ? 256 : 512;
        mark(h * ctx * width, width);
        if (kv8) mark((4 * 256 + h * 16) * ctx, 16);
    }
    return need;
}

// Keep the aligned policy unchanged. Shared tail pages can cost more
// than an eager allocation on small nonaligned caches.
inline bool saves_first_step(std::size_t ctx, bool packed, std::size_t gran, std::size_t bytes) {
    if (ctx % step == 0) return true;
    const auto first = pages(ctx, packed, step, gran, (bytes + gran - 1) / gran);
    return std::count(first.begin(), first.end(), 1) * gran < bytes;
}
}

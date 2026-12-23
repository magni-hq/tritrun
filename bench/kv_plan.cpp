#include "../src/kv_plan.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using kv_plan::eligible;
    for (int ctx : {4096, 4097, 8191, 8192, 8193, 8448, 12288, 32768, 33024, 262143, 262144}) {
        assert(!eligible(ctx, true, true) && !eligible(ctx, true, false));
        assert(eligible(ctx, false, false) == (ctx > 4096 && ctx % 4096 == 0));
        assert(eligible(ctx, false, true) == (ctx >= 8192));
    }
    int cases = 0;
    for (size_t ctx : {8192, 8193, 8448, 12287, 12288, 32768, 33024, 262143, 262144})
    for (bool packed : {false, true})
    for (size_t gran : {65536, 131072, 1048576, 2097152}) {
        const size_t bytes = ctx * (packed ? 1088 : 2048);
        const size_t count = (bytes + gran - 1) / gran;
        std::vector<char> prior(count);
        for (size_t n = 0; ; n = std::min(ctx, n + 4096)) {
            const auto need = kv_plan::pages(ctx, packed, n, gran, count);
            // Independent oracle walks planes in storage order and checks
            // each page for overlap with a live prefix of any plane.
            size_t mapped = 0;
            for (size_t page = 0; page < count; ++page) {
                size_t start = 0;
                bool hit = false;
                for (int plane = 0; plane < (packed ? 8 : 4); ++plane) {
                    const size_t stride = !packed ? 512 : plane < 4 ? 256 : 16;
                    hit |= n && start < (page+1)*gran && start + n*stride > page*gran;
                    start += ctx * stride;
                }
                assert(start == bytes && need.at(page) == hit);
                assert(!prior[page] || hit);
                assert(n != ctx || hit);
                mapped += hit * gran;
            }
            if (n == 4096)
                assert(kv_plan::saves_first_step(ctx, packed, gran, bytes) == (ctx % 4096 == 0 || mapped < bytes));
            if ((ctx == 8448 || ctx == 33024) && n == 4096 && gran == 2097152)
                std::printf("ctx %zu packed %d eager %zu mapped %zu\n", ctx, packed, bytes*32, mapped*32);
            prior = need;
            ++cases;
            if (n == ctx) break;
        }
    }
    std::printf("%d page sets passed\n", cases);
}

#include "attention_inputs.hpp"
#include <algorithm>
#include <initializer_list>
#include <cstdio>

int main() {
    int cases = 0;
    for (int ctx : {256, 1024, 1280, 1536, 8192, 8704, 32768, 33280}) {
        for (int n = 1; n <= 128; ++n) {
            for (int prompt = 1; prompt <= n; ++prompt) {
                int slots[129], pos[129];
                auto reset = [&] {
                    std::fill_n(slots, 129, -1);
                    std::fill_n(pos, 129, -1);
                };
                reset();
                const int edges[] = {0, 1, 31, 32, 33, 127, 255};
                attention_inputs(n, ctx, prompt, false, slots, pos);
                for (int i = 0; i < n; ++i) {
                    int expected = i >= n-prompt ? ctx-n+i : (n == 8 ? edges[i] : ctx-1-i);
                    if (pos[i] != expected || slots[i] != (i < n-prompt ? n-prompt-i : 0)) return 1;
                }
                if (slots[n] != -1 || pos[n] != -1) return 8;
                reset();
                attention_inputs(n, ctx, prompt, true, slots, pos);
                if (slots[n] != -1 || pos[n] != -1) return 2;
                for (int i = 0; i < n; ++i) {
                    if (pos[i] < 0 || pos[i] >= ctx || (i && pos[i-1] >= pos[i])) return 3;
                    if (i < n-prompt) {
                        if (slots[i] != n-prompt-i || pos[i] >= ctx-prompt) return 4;
                        // Each interior point must round down to the preceding token.
                        const int intervals = n - prompt - 1;
                        if (intervals > 0) {
                            long long rem = 1LL*i*(ctx-prompt-1) - 1LL*pos[i]*intervals;
                            if (rem < 0 || rem >= intervals) return 9;
                        }
                    } else if (slots[i] || pos[i] != ctx-n+i) return 5;
                }
                if (n > prompt && pos[0] != 0) return 6;
                if (n-prompt > 1 && pos[n-prompt-1] != ctx-prompt-1) return 7;
                ++cases;
            }
        }
    }
    int staggered = 0;
    for (int n = 1; n <= 128; ++n) {
        const int first = 8 * (n - 1) + 1;
        for (int live : {first - 1, first, 1025, 1279, 33280}) {
            int slots[129], pos[129];
            std::fill_n(slots, 129, -1);
            std::fill_n(pos, 129, -1);
            const bool ok = attention_staggered(n, live, slots, pos);
            if (ok != (live >= first)) return 10;
            for (int i = 0; i <= 128; ++i) {
                if (ok && i < n) {
                    if (slots[i] != i || pos[i] != live - 1 - i * 8) return 11;
                } else if (slots[i] != -1 || pos[i] != -1) return 12;
            }
            ++staggered;
        }
    }
    int slots[129], pos[129];
    for (int n : {-1, 0, 129})
        if (attention_staggered(n, 1536, slots, pos)) return 13;
    std::printf("%d staggered cases checked\n", staggered);
    std::printf("%d shapes checked in both modes\n", cases);
}

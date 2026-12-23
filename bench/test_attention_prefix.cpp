#include "attention_inputs.hpp"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

int main() {
    int shapes = 0;
    for (int rows = 1; rows <= 128; ++rows) {
        for (int prompt = 1; prompt <= rows; ++prompt) {
            for (int live : {rows, rows+1, 129, 1025, 8193, 32769}) {
                int slots[128], pos[128];
                std::fill_n(slots, 128, -1);
                std::fill_n(pos, 128, -1);
                attention_inputs(rows, live, prompt, true, slots, pos);
                for (int i = 0; i < rows; ++i) {
                    if (slots[i] != std::max(0, rows-prompt-i)) return 1;
                    if (pos[i] < 0 || pos[i] >= live || (i && pos[i] <= pos[i-1])) return 2;
                    if (!slots[i] && pos[i] != live-rows+i) return 3;
                }
                ++shapes;
            }
        }
    }
    int layouts = 0;
    for (int rows : {1, 8, 32, 64, 128}) {
        // Distinct exact float tags for each element, including both statistics.
        int cap = rows <= 32 ? 64 : 17;
        int heads = rows*24, size = heads*cap*258;
        std::vector<float> src(size), dst(size);
        std::iota(src.begin(), src.end(), 0.f);
        for (int live : {1, cap/2, cap-1, cap}) {
            std::fill(dst.begin(), dst.end(), -1.f);
            attention_prefix(dst.data(), src.data(), rows, live, cap,
                [](float* d, int dp, const float* s, int sp, int w, int h) {
                    for (int i = 0; i < h; ++i) std::copy_n(s+i*sp, w, d+i*dp);
                });
            int i = 0;
            for (int width : {256, 2}) {
                for (int h = 0; h < heads; ++h) {
                    for (int j = 0; j < live*width; ++j) {
                        int full = (width == 2 ? heads*cap*256 : 0) + h*cap*width + j;
                        if (dst[i++] != full) return 4;
                    }
                }
            }
            for (; i < size; ++i) if (dst[i] != -1.f) return 5;
            ++layouts;
        }
    }
    std::printf("%d active prefixes and %d split layouts checked\n", shapes, layouts);
}

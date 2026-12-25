// c++ -std=c++17 tools/check_f16.cpp -o /tmp/check_f16 && /tmp/check_f16
#include "../src/gguf.hpp"

int main() {
    alignas(4) uint8_t bytes[3];
    for (unsigned h = 0; h < 65536; ++h) {
        bytes[1] = h & 255;
        bytes[2] = h >> 8;
        const float got = gguf::read_f16(bytes + 1);
        const int exp = (h >> 10) & 31, frac = h & 1023;
        const bool negative = (h >> 15) != 0;
        bool ok = std::signbit(got) == negative;
        if (exp == 31) {
            ok &= frac ? std::isnan(got) : std::isinf(got);
        } else {
            const double magnitude = exp ? std::ldexp(1.0 + frac / 1024.0, exp - 15)
                                         : frac / 16777216.0;
            ok &= std::fabs(got) == magnitude;
        }
        if (!ok) {
            std::fprintf(stderr, "binary16 0x%04x decoded as %a\n", h, got);
            return 1;
        }
    }
    std::puts("65536 binary16 patterns passed");
}

"""Exercise projection fragment loads on the host with tagged weight words."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class ProjectionLoads(unittest.TestCase):
    def test_fragment_order(self):
        text = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        kernel = text.index("void mvm_mma_kernel(")

        def section(begin, end):
            start = text.index(begin, kernel)
            return text[start:text.index(end, start)]

        source = r"""
#include <initializer_list>
#include <cstdint>
#include <cstddef>
using u32 = uint32_t;
void __syncwarp() {}

bool direct(int Shape, int Tiles, bool Partial) {
    return CONDITION;
}

int main() {
    for (int shape = 0; shape <= 5; ++shape)
        for (int tiles : {1, 2})
            for (bool partial : {false, true})
                if (direct(shape, tiles, partial) !=
                    (!partial && tiles == 2 && (shape == 1 || shape == 2))) return 1;

    constexpr int CH = 1024, RT = 1, G = 5, Shape = 1, Tiles = 2, g0 = 1;
    constexpr bool Partial = false, Shaped = true, Packed = true;
    static u32 W[2 * G * 7 * CH];
    for (u32 i = 0; i < sizeof(W) / sizeof(u32); ++i) W[i] = i * 2654435761u;
    for (int wrow = 0; wrow < 2 * CH; wrow += 32) {
        const int rowb = wrow / 256 * 256;
        for (int lane = 0; lane < 32; ++lane) {
            const int tq = lane % 4, gq = lane / 4;
            INITIAL
            for (int g = g0; g < G; ++g) {
                u32 lo[1][4], hi[1][4];
                DECODE }
                for (int q = 0; q < 7; ++q) {
                    const int row = wrow + (q < 4 ? 8 * q + lane / 4 : lane);
                    const int col = q < 4 ? lane % 4 : q;
                    const u32 word = W[((row / CH * G + g) * 7 + col) * CH + row % CH];
                    if (w[0][q] != word) return 2;
                    if (q < 4 && (lo[0][q] != (word & 0xff00ffu) ||
                                  hi[0][q] != ((word >> 8) & 0xff00ffu))) return 3;
                }
                if (g + 1 < G) {
                    NEXT
                    const int j = 0;
                    MAGNITUDE
                    TAIL
                }
            }
        }
    }
}
"""
        def statement(begin):
            start = text.index(begin, kernel)
            return text[start:text.index("\n", start)]

        condition = section("constexpr bool Direct = ", ";").split(" = ", 1)[1]
        source = source.replace("CONDITION", condition)
        source = source.replace("INITIAL", section("const u32* Wc = ", "pdl_wait();"))
        source = source.replace("DECODE", section("if constexpr (Direct) {", "} else if constexpr (Transpose)"))
        source = source.replace("NEXT", statement("const u32* Wn = "))
        source = source.replace("MAGNITUDE", statement("for (int q = 0; q < 4; ++q) w[j][q] = Wn["))
        source = source.replace("TAIL", statement("for (int q2 = 4; q2 < 7; ++q2) w[j][q2] = Wn["))
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "projection"
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           text=True, input=source, check=True)
            subprocess.run([exe], check=True)

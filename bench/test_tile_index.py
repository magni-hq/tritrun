"""Run the narrow MMA tile indexing statements on the host, without CUDA."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class TileIndex(unittest.TestCase):
    def test_windows(self):
        text = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        kernel = text.index("void mvm_mma_kernel(")

        def section(begin, end):
            i = text.index(begin, kernel)
            return text[i:text.index(end, i)]

        source = r"""
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <vector>
using namespace std;
using u32 = unsigned;
struct alignas(16) uint4 { u32 x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
uint4 make_uint4(u32 x, u32 y, u32 z, u32 w) { return {x,y,z,w}; }
constexpr int MMA_GB = 80, F_MAGIC_I = 0x4B400000;
int live_rows(int Tiles, int total, int start, bool Partial, bool Fixed, bool Shaped) {
    COUNT
    return K;
}
OVERRIDE
int main(int argc, char** argv) {
    assert(tile_override() == atoi(argv[1]));
    constexpr int G = 11, nw = 7, x0 = 3, start = 16;
    vector<uint4> input(16 * G * 8);
    unsigned id = 1;
    auto A = input.data();
    for (auto& v : input) v = {id++, id++, id++, id++};
    alignas(16) float d8[16 * G * 4];
    alignas(16) int sa[16 * G * 4];
    for (int i = 0; i < 16 * G * 4; ++i) {
        d8[i] = i + 1;
        sa[i] = i - 350;
    }
    // Both the fixed feed-forward projection and the other specialized
    // shapes can finish with a partially occupied two-tile window.
    for (bool fixed : {false, true}) {
        for (int n = 9; n <= 16; ++n)
            assert(live_rows(2, start + n, start, true, fixed, !fixed) == n);
        assert(live_rows(2, start + 32, start, false, fixed, !fixed) == 16);
    }
    struct Layout { int tiles; bool pad; };
    for (auto [Tiles, Pad] : {Layout{1,false}, Layout{2,false}, Layout{2,true}})
    for (int rows = 1; rows <= Tiles * 8; ++rows) {
        int K = live_rows(Tiles, start + rows, start, false, false, false);
        assert(K == rows);
        // Poison unused fragments so a missing second-tile guard cannot read zero.
        vector<uint4> scratch((nw * Tiles + 8) * MMA_GB, {1,1,1,1});
        auto sX = scratch.data();
        for (int tid = 0; tid < 256; ++tid) {
            STAGE
        }
        for (size_t i = nw * Tiles * MMA_GB; i < scratch.size(); ++i) {
            auto v = scratch[i];
            assert(v.x == 1 && v.y == 1 && v.z == 1 && v.w == 1);
        }
        for (int g = x0; g < x0 + nw; ++g) {
            GROUP
            uint4 bv[2];
            float4 dv[2];
            int4 mv[2];
            for (int lane = 0; lane < 32; ++lane) {
                int gq = lane / 4, tq = lane % 4;
                for (int q : {0, 2}) for (int tile = 0; tile < Tiles; ++tile) {
                    LOAD
                    // Each lane loads two sub-blocks for two consecutive rows.
                    // Derive their source indices without using the shared layout.
                    auto d = dv[tile];
                    auto m = mv[tile];
                    float scales[] = {d.x, d.y, d.z, d.w};
                    int sums[] = {m.x, m.y, m.z, m.w};
                    for (int j = 0; j < 4; ++j) {
                        int token = 8 * tile + 2 * tq + j / 2;
                        if (!Pad && token >= rows) continue;
                        int i = (min(token, rows - 1) * G + g) * 4 + q + j % 2;
                        assert(scales[j] == i + 1);
                        assert(sums[j] == F_MAGIC_I - (i - 350));
                    }
                    int row = 8 * tile + gq;
                    u32 word = ((row * G + g) * 8 + 2 * q) * 4 + tq + 1;
                    auto v = bv[tile];
                    assert(v.x == (row < rows ? word : 0));
                    assert(v.y == (row < rows ? word + 4 : 0));
                    assert(v.z == (row < rows ? word + 8 : 0));
                    assert(v.w == (row < rows ? word + 12 : 0));
                }
            }
        }
        constexpr int RT = 1, parts = 2, part = 1, yrows = 32, wrow = 0;
        float inverse[2][2] = {{1,2},{3,4}}, acc[2][1][2][4];
        vector<float> Y(16 * parts * yrows, -1);
        for (int lane = 0; lane < 32; ++lane) {
            int gq = lane / 4, tq = lane % 4;
            for (int tile = 0; tile < Tiles; ++tile)
                for (int j = 0; j < RT; ++j)
                    for (int f = 0; f < 2; ++f)
                        for (int p = 0; p < 4; ++p) {
                            acc[tile][j][f][p] = 100 * tile + 16 * f + 8 * (p / 2) + gq;
                            STORE
                        }
        }
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 64; ++c) {
            int expected = r < rows && c >= 32 ? (100 * (r / 8) + c - 32) * inverse[r/8][r%2] : -1;
            assert(Y[r * 64 + c] == expected);
        }
    }
}
"""
        for key, begin, end in (
            ("OVERRIDE", "static int tile_override()", "bool small_test()"),
            ("COUNT", "const int K = ", "\n"),
            ("STAGE", "for (int i = tid; i < K * nw * 8;", "\n        }\n        __syncthreads();"),
            ("GROUP", "const uint4* group = sX", "const u32* Wn"),
            ("LOAD", "const uint4* X = group + tile", "\n                    }"),
            ("STORE", "const int tok = tile ", "\n                }"),
        ):
            source = source.replace(key, section(begin, end))
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "tile_index"
            subprocess.run(["g++", "-std=c++17", "-fno-strict-aliasing", "-x", "c++",
                            "-o", exe, "-"], input=source, text=True, check=True)
            for setting, expected in ((None, 0), ("1", 1), ("2", 2), ("invalid", 1)):
                env = os.environ.copy()
                env.pop("TR_MMA_TILES", None)
                if setting is not None:
                    env["TR_MMA_TILES"] = setting
                subprocess.run([exe, str(expected)], env=env, check=True)

"""Check the shared-memory exchanges in the radix-four rotation on the host."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PackedRotation(unittest.TestCase):
    def test_exchange(self):
        engine = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        begin = engine.index("#define HAD4", engine.index("void prep_kernel("))
        end = engine.index("// elements 4 tid", begin)
        # Execute each stage for all threads before moving to the next stage.
        # Each butterfly reads and writes its own four disjoint slots.
        stage = engine[begin:end]
        thread = "for (int tid = 0; tid < 256; ++tid) { auto& v = regs[tid]; "
        stage = stage.replace("    HAD4(v)", thread + "HAD4(v)", 1)
        stage = stage.replace("__syncthreads();", "}", 1)
        stage = stage.replace("const int b =", thread + "const int b =")
        stage = stage.replace("if (Packed && sh <= 4) __syncwarp();", "")
        stage = stage.replace("else __syncthreads();", "}")
        stage = stage.replace("const float4 tail", thread + "const float4 tail") + "}"
        source = r"""
#include <cassert>
#include <cstring>
#include <random>
struct float4 { float x, y, z, w; };
template<bool Packed> void rotate(float (&regs)[256][4]) {
    alignas(16) float s[1024] = {};
""" + stage + r"""
}
int main() {
    std::mt19937 rng(42);
    for (int n = 0; n < 2048; ++n) {
        float x[1024] = {}, a[256][4], b[256][4];
        if (n < 1024) x[n] = 1;
        else for (float& f : x) {
            unsigned bits = (rng() & 0x807fffffu) | ((rng() % 200 + 20) << 23);
            if (n == 1024) bits &= 0x80000000u;
            std::memcpy(&f, &bits, sizeof f);
        }
        for (int i = 0; i < 1024; ++i) a[i % 256][i / 256] = b[i % 256][i / 256] = x[i];
        rotate<false>(a);
        rotate<true>(b);
        for (int step = 256; step; step /= 4)
            for (int j = 0; j < 1024; ++j) if (!(j & (3 * step))) {
                float v[4];
                for (int q = 0; q < 4; ++q) v[q] = x[j + q * step];
                HAD4(v)
                for (int q = 0; q < 4; ++q) x[j + q * step] = v[q];
            }
        assert(!std::memcmp(x, a, sizeof x));
        assert(!std::memcmp(x, b, sizeof x));
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "rotation"
            subprocess.run(["g++", "-std=c++17", "-O2", "-fno-strict-aliasing",
                            "-x", "c++", "-", "-o", exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()

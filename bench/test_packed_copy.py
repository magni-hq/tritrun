"""Exercise the packed activation copy without a CUDA device."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PackedCopy(unittest.TestCase):
    def test_window(self):
        engine = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        kernel = engine.index("void mvm_mma_kernel(")
        packed = engine.index("if constexpr (Packed) {", kernel)
        begin = engine.index("for (int i = tid;", packed)
        end = engine.index("cp_async_commit();", begin)
        # The asynchronous helper only issues a copy on SM80 and later.
        source = """
#include <algorithm>
#include <vector>
using uint4 = unsigned;
using std::size_t;
static void cp_async16(uint4* dst, const uint4* src) {
#if __CUDA_ARCH__ >= 800
    *dst = *src;
#endif
}
int main() {
    const int MMA_GB = 80;
    for (int Tiles : {1, 2}) {
        std::vector<uint4> input(136 * Tiles * MMA_GB);
        for (size_t i = 0; i < input.size(); ++i) input[i] = i + 1;
        const auto* A = input.data();
        for (int win = 1; win <= 24 / Tiles; ++win) {
            for (int x0 = 0; x0 < 136; x0 += win) {
                int nw = std::min(win, 136 - x0);
                std::vector<uint4> output(nw * Tiles * MMA_GB);
                auto* sX = output.data();
                for (int tid = 0; tid < 256; ++tid) {
                    COPY_LOOP
                }
                if (!std::equal(output.begin(), output.end(), A + x0 * Tiles * MMA_GB))
                    return 1;
            }
        }
    }
}
""".replace("COPY_LOOP", engine[begin:end])
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "copy")
            for arch in (750, 800):
                with self.subTest(arch=arch):
                    subprocess.run(["g++", "-std=c++17", f"-D__CUDA_ARCH__={arch}",
                                    "-x", "c++", "-o", exe, "-"],
                                   input=source, text=True, check=True)
                    subprocess.run([exe], check=True)

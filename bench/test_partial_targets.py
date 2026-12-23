"""Exercise the actual partial tile selector in both build modes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PartialTargets(unittest.TestCase):
    def test_partial_dispatch(self):
        src = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        begin = src.index("static int tile_override()")
        end = src.index("// --- launches ---", begin)
        source = """
#include <algorithm>
#include <cstdlib>
struct Engine {
    int cc, mma_wg, g_mma_rt;
    bool active;
    bool grid_decode() const { return active; }
""" + src[begin:end] + """
};
int main() {
    const int widths[] = {9,15,25,31,33,40,41,47,49,56,57,63};
    for (int cc : {70,75,80,86,89,90,100,103,120}) {
        for (int budget = 4; budget <= 24; ++budget) {
            bool supported = cc == 103 && budget >= 20;
#ifdef TR_PACK_TEST
            supported |= cc == 75 || cc == 86 || cc == 89 || cc == 120;
#endif
            for (int rt : {1,2}) for (bool active : {false,true}) {
                Engine e{cc,budget,rt,active};
                for (int k = 0; k <= 129; ++k) {
                    bool listed = std::find(widths,widths+12,k) != widths+12;
                    bool full = cc == 103;
#if defined(TR_PACK_TEST) && defined(TR_PACK_ALL_PARTIAL)
                    full = true;
#endif
                    if (full)
                        listed = k % 16 && ((k >= 9 && k <= 15) || (k >= 25 && k <= 127));
                    bool expected = supported && active && rt == 1 && listed
                                    && !std::getenv("TR_MMA_TILES");
                    if (e.partial_grid(k) != expected) return 1;
                    if (e.partial_grid(k) && e.packed_grid(k)) return 2;
                }
            }
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "dispatch")
            for flags in ([], ["-DTR_PACK_TEST"], ["-DTR_PACK_ALL_PARTIAL"],
                          ["-DTR_PACK_TEST", "-DTR_PACK_ALL_PARTIAL"]):
                subprocess.run(["g++", "-std=c++17", *flags, "-x", "c++", "-o", exe, "-"],
                               input=source, text=True, check=True)
                for override in (None, "1", "2"):
                    env = os.environ.copy()
                    env.pop("TR_MMA_TILES", None)
                    if override:
                        env["TR_MMA_TILES"] = override
                    with self.subTest(flags=flags, override=override):
                        subprocess.run([exe], env=env, check=True)

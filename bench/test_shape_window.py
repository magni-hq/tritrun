"""Check packed projection selection without a GPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class ShapeWindow(unittest.TestCase):
    def test_partition_budget(self):
        engine = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        start = engine.index("const bool specialize =", engine.index("#define PACKED_GO"))
        end = engine.index("#undef PACKED_GO", start)
        source = """
#include <cassert>
struct Engine {
    int cc;
    bool small_test() const { return cc == 75; }
    int choose(int K, int G, int parts, int yrows, bool ss, int mma_wg, bool gate) {
        struct { bool gy; } ga{gate};
        const bool fixed = false;
#define PACKED_GO(gt, tiles, fix, groups, shape) return shape
""" + engine[start:end] + """
#undef PACKED_GO
    }
};
int main() {
    struct Projection { int groups, parts, rows, per_tile, id; bool norm; };
    Projection cases[] = {{40,8,14336,5,1,true}, {40,8,16384,5,2,true},
                          {48,24,5120,2,3,false}, {136,24,5120,6,4,false}};
    int arch[] = {75, 103};
    int widths[] = {8,16,32,48,64,80,96,112,128};
    for (int cc : arch) for (auto p : cases) for (int k : widths) {
        const bool gate = p.id == 2 && k == 8;
        const int needed = p.per_tile * (k == 8 ? 1 : 2);
        const bool eligible = k == 8 || k == 32 || k == 64 || k == 128 ||
                              (cc == 103 && (k == 48 || k == 80 || k == 96 || k == 112));
        for (int budget = 1; budget <= 24; ++budget) {
            Engine e{cc};
            assert(e.choose(k,p.groups,p.parts,p.rows,p.norm,budget,gate)
                   == (eligible && budget >= needed ? p.id : 0));
            assert(!e.choose(k,p.groups,p.parts,p.rows,!p.norm,budget,gate));
            assert(!e.choose(k,p.groups,p.parts,p.rows,p.norm,budget,!gate));
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "windows")
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           input=source, text=True, check=True)
            subprocess.run([exe], check=True)

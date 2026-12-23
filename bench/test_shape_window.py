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

    def test_partial_windows(self):
        engine = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        start = engine.index("#define PARTIAL_GO")
        end = engine.index("#undef PARTIAL_GO", start)
        source = """
#include <cassert>
#include <initializer_list>
struct dim3 { int x, y, z; dim3(int x,int y=1,int z=1):x(x),y(y),z(z){} };
template<int RT, bool GT, int Tiles, bool Fixed, bool Pad, bool Packed, int S, bool Partial>
constexpr int mvm_mma_kernel = S + 8*Partial + 16*Fixed;
struct Engine {
    int cc, mma_wg;
""" + engine[engine.index("    bool small_test() const"):engine.index("    bool packed_grid(int K) const")] + """
    int choose(int K, int G, int parts, int yrows, bool ss, bool gate) {
        struct { bool gy; } ga{gate};
        int prefix=K, window=7, nb=1, MMA_GB=80;
        int st=0,w=0,A_=0,d8_=0,sa_=0,y=0,gr=0;
""" + engine[start:end].replace("klaunch(", "return launch(") + """
#undef PARTIAL_GO
    }
    template<class... Args>
    int launch(bool, int id, dim3 grid, dim3 block, int bytes, Args...) {
        int windows[] = {7,5,5,2,6,10};
        assert(bytes == windows[id%8]*2*80*16);
        if (id) assert(grid.z == 2);
        return id;
    }
};
int main() {
    struct Case { int groups, parts, rows, id; bool norm; };
    Case cases[]={{40,8,14336,9,true}, {40,8,16384,10,true},
                  {48,24,5120,11,false}, {136,24,5120,12,false}, {40,4,34816,29,false}};
    for (int cc : {70,75,80,86,89,90,100,103,120}) for (int budget=4; budget<=24; ++budget)
    for (auto p : cases) {
        Engine e{cc, budget};
        bool enabled = cc == 103 && budget >= 20;
#if defined(TR_PACK_TEST) && defined(TR_PARTIAL_SHAPE_TEST)
        int need[] = {0,10,10,4,12,20};
        enabled |= (cc==75 || cc==86 || cc==89 || cc==120) && budget >= need[p.id%8];
#endif
        for (int k=9; k<=127; ++k) {
            for (int mask=0; mask<16; ++mask) {
                int id=e.choose(k,p.groups+!!(mask&1),p.parts+!!(mask&2),p.rows+!!(mask&4),p.norm,mask&8);
                assert(id == (enabled && !mask && k==31 ? p.id : 0));
            }
            assert(e.choose(k,p.groups,p.parts,p.rows,!p.norm,false) ==
                   (enabled && k==31 && p.id==29 ? 29 : 0));
        }
    }
}
"""
        pack, shape = "-DTR_PACK_TEST", "-DTR_PARTIAL_SHAPE_TEST"
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "partial")
            for flags in ([], [pack], [shape], [pack, shape]):
                subprocess.run(["g++", "-O2", *flags, "-std=c++17", "-x", "c++", "-", "-o", exe],
                               input=source, text=True, check=True)
                subprocess.run([exe], check=True)

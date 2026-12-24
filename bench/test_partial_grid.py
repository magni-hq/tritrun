"""Check the partial packed grid on the host without a GPU."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1] / "src/engine.cu"


def build(source, name):
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / name)
        subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                       input=source, text=True, check=True)
        subprocess.run([exe], check=True)


def between(text, first, last, start=0):
    begin = text.index(first, start)
    return text[begin:text.index(last, begin)]


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PartialGrid(unittest.TestCase):
    def setUp(self):
        self.engine = ENGINE.read_text()

    def test_gates(self):
        gates = between(self.engine, "    bool packed_grid(int K) const {", "    // --- launches ---")
        odd = self.engine.index("// Keep an odd final tile narrow.")
        line = self.engine.rindex("if (", 0, odd)
        cond = self.engine[line + 3:self.engine.index("{", line)].strip()
        source = """
#include <cassert>
int g_mma_rt;
struct Engine {
    int cc, mma_wg; bool exact, over, test;
    bool grid_decode() const { return exact; }
    bool tile_override() const { return over; }
    bool small_test() const { return test; }
""" + gates + """
    bool odd(int K) const { return """ + cond + """; }
};
int main() {
    for (int mask = 0; mask < 128; ++mask) for (int K = 1; K <= 136; ++K) {
        g_mma_rt = mask & 1 ? 2 : 1;
        Engine e{mask & 2 ? 90 : 103, mask & 4 ? 19 : 20, !(mask & 8), bool(mask & 16), bool(mask & 32)};
        const bool sm103 = mask & 64 ? false : !(mask & 2);
        if (mask & 64) e.cc = 100;
        const bool live = !(mask & 1) && !(mask & 4) && !(mask & 8) && !(mask & 16);
        const bool width = K % 16 && ((K >= 9 && K <= 15) || (K >= 25 && K <= 127));
        const bool full = K == 8 || (K >= 16 && K <= 128 && K % 16 == 0);
        assert(e.partial_grid(K) == (live && sm103 && width));
        assert(e.packed_grid(K) == (!(mask & 1) && !(mask & 8) && !(mask & 16) && full
                                    && ((sm103 && !(mask & 4)) || (mask & 32))));
        assert(!(e.partial_grid(K) && e.packed_grid(K)));
        assert(e.odd(K) == width);
    }
}
"""
        build(source, "gates")

    def test_partial_launches(self):
        start = self.engine.index("const int prefix = K % 16 <= 8 ? K / 16 * 16 : K;")
        stop = self.engine.index("++packed_launches;", start)
        body = self.engine[start:self.engine.index("return;", stop) + len("return;")]
        source = """
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>
typedef unsigned long long ssq_t;
struct dim3 { int x, y, z; dim3(int x, int y = 1, int z = 1) : x(x), y(y), z(z) {} };
struct GateArgs { int gy; };
static const int MMA_GB = 80;
template <int RT, bool GT, int Tiles = 1, bool Fixed = false, bool Pad = false, bool Packed = false, int S = 0, bool Partial = false>
constexpr int mvm_mma_kernel = RT * 100000 + GT * 10000 + Tiles * 1000 + Fixed * 100 + Pad * 10 + Packed + 2 * S;
constexpr int MVM_LP = 3;
template <int K, int NT, int RPT, int PFD, int LP, bool Gate, int Fold>
constexpr int mvm_vec_kernel = K == 1 && NT == 256 && RPT == 1 && PFD == 1 && LP == MVM_LP && !Gate && Fold == 1 ? -1 : -2;
size_t MVM_SMEM(int K, int G, int parts) { return K * ((G + parts - 1) / parts) * 160; }
struct Launch { int kernel; dim3 grid; size_t bytes; const signed char* A; const float* d8; const int* sa;
                float* y; int total; const ssq_t* ss; int wg; };
static signed char Abuf[128 * 64 * 160];
static float d8buf[128 * 64 * 4], ybuf[128 * 8 * 1024];
static int sabuf[128 * 64 * 4];
static ssq_t ssbuf[128];
struct Engine {
    int cc = 103, mma_wg = 24;
    unsigned paired_launches = 0, packed_launches = 0;
    std::vector<Launch> launches;
    template <class... Rest>
    void klaunch(bool, int kernel, dim3 grid, dim3, size_t bytes, int, int, const signed char* A, const float* d8,
                 const int* sa, float* y, int, int, int, int total, const ssq_t* ss, GateArgs, int wg, int) {
        launches.push_back({kernel, grid, bytes, A, d8, sa, y, total, ss, wg});
    }
    void klaunch(bool, int kernel, dim3 grid, dim3 block, size_t bytes, int, int, const signed char* A,
                 const float* d8, const int* sa, float* y, int G, int parts, int yrows, const ssq_t* ss, GateArgs) {
        assert(block.x == 256 && block.y == 1 && block.z == 1);
        assert(G == 64 && parts == 8 && yrows == 1024);
        launches.push_back({kernel, grid, bytes, A, d8, sa, y, 1, ss, 0});
    }
    void run(int K, int G, int parts, int yrows, const ssq_t* ss, int wg) {
        const int nb = yrows / 256, st = 0, w = 0, gr = 1;
        const size_t sm = (size_t) wg * MMA_GB * 16;
        GateArgs ga{0};
        const signed char* A_ = Abuf; const float* d8_ = d8buf; const int* sa_ = sabuf;
        float* y = ybuf;
""" + body + """
    }
};
int main() {
    const int paired = mvm_mma_kernel<1, false, 2, false, false, true>;
    const int single = mvm_mma_kernel<1, false, 1, false, false, true>;
    for (int K = 9; K <= 127; ++K) for (int nul = 0; nul < 2; ++nul) for (int wg = 3; wg <= 14; wg += 11) {
        if (!(K % 16) || (K > 15 && K < 25)) continue;
        const int G = 64, parts = 8, yrows = 1024;
        const ssq_t* ss = nul ? nullptr : ssbuf;
        Engine e;
        e.run(K, G, parts, yrows, ss, wg);
        const int rows = K % 16 > 8 ? K : K - K % 16;
        assert(e.paired_launches == 1 && e.packed_launches == 1);
        assert(e.launches.size() == (rows < K ? 2u : 1u));
        const Launch& a = e.launches[0];
        assert(a.kernel == paired && a.total == rows && a.grid.x == 4 && a.grid.y == parts);
        assert(a.grid.z == (rows + 15) / 16 && 16 * a.grid.z - rows < 8);
        assert(a.A == Abuf && a.d8 == d8buf && a.sa == sabuf && a.y == ybuf && a.ss == ss);
        const int window = std::min(wg, 24 / 2);
        assert(a.wg == window && a.bytes == (size_t) window * 2 * MMA_GB * 16);
        if (rows == K) continue;
        const Launch& b = e.launches[1];
        const bool vector = K % 16 == 1;
        assert(b.kernel == (vector ? -1 : single) && b.total == K - rows && b.total <= 8);
        assert(b.grid.x == 4 && b.grid.y == parts && b.grid.z == 1);
        assert(b.A == Abuf + (size_t) rows * G * 160 && b.d8 == d8buf + rows * G * 4 && b.sa == sabuf + rows * G * 4);
        assert(b.y == ybuf + (size_t) rows * parts * yrows && b.ss == (ss ? ssbuf + rows : nullptr));
        if (vector) assert(b.wg == 0 && b.bytes == 8 * 160);
        else assert(b.wg == wg && b.bytes == (size_t) wg * MMA_GB * 16);
    }
    // Every window at 31 rows passes the groups its shared buffer holds.
    struct Shape { int G, parts, yrows; bool ss; };
    const Shape shapes[] = {{40, 8, 14336, true}, {40, 8, 16384, true}, {48, 24, 5120, false},
                            {136, 24, 5120, false}, {40, 4, 34816, false}, {64, 8, 1024, true}};
    for (const Shape& p : shapes) for (int wg = 1; wg <= 12; ++wg) {
        Engine e;
        e.run(31, p.G, p.parts, p.yrows, p.ss ? ssbuf : nullptr, wg);
        assert(e.launches.size() == 1u && e.launches[0].total == 31 && e.launches[0].grid.z == 2);
        assert(e.launches[0].bytes == (size_t) e.launches[0].wg * 2 * MMA_GB * 16);
        assert(e.launches[0].wg <= 12 && e.paired_launches == 1 && e.packed_launches == 1);
    }
}
"""
        build(source, "launches")

    def test_fixed_widths(self):
        start = self.engine.index("const bool specialize =", self.engine.index("#define PACKED_GO"))
        end = self.engine.index("#undef PACKED_GO", start)
        source = """
#include <cassert>
struct Engine {
    int cc;
    bool small_test() const { return cc == 75; }
    int choose(int K, bool fixed, bool gate) {
        const int G = 40, parts = 4, yrows = 34816, mma_wg = 24;
        const bool ss = false;
        const int wg = 7, window = 9;
        struct { bool gy; } ga{gate};
#define PACKED_GO(gt, tiles, fix, groups, shape) return 10000 * shape + 1000 * fix + 100 * groups + 10 * tiles + gt
""" + self.engine[start:end] + """
#undef PACKED_GO
    }
};
int main() {
    const int arch[] = {75, 103};
    for (int cc : arch) for (int K = 8; K <= 128; K += 8) for (int f = 0; f < 4; ++f) {
        if (K != 8 && K % 16) continue;
        const bool fixed = f & 1, gate = f & 2;
        const int tiles = K == 8 ? 1 : 2;
        int want = 10000 * 0 + 100 * 0 + 10 * tiles;
        if (gate) want = 10 + 1;
        else if (fixed) want = (cc == 103 ? 50000 : 0) + 1000 + 1000 + 10 * tiles;
        Engine e{cc};
        const int got = e.choose(K, fixed, gate);
        if (gate) assert(got % 100 == want);
        else if (fixed) assert(got == want);
        else assert(got / 1000 == 0 && got % 100 == 10 * tiles);
    }
}
"""
        build(source, "fixed")

    def test_prep_kernels(self):
        body = between(self.engine, "        if (partial_grid(K)) {\n#define PACK_GO", "#undef PREP_GO")
        attn = between(self.engine, "        if (partial_grid(K)) prep_kernel<1, true, true>", "    }\n",
                       self.engine.index("a.wide = K > 8 && !grid_decode(); a.apart"))
        attn = re.sub(r"(prep_kernel<[^;<>]*>)<<<[^;]*?>>>\([^;]*?\);", r"chosen = \1;", attn)
        self.assertEqual(attn.count("chosen ="), 3)
        source = """
#include <cassert>
struct dim3 { int x, y, z; dim3(int x, int y = 1, int z = 1) : x(x), y(y), z(z) {} };
#define GRP_SW(g, X) { switch (g) { case 8: X(8); break; case 4: X(4); break; case 2: X(2); break; default: X(1); } }
template <int GRP, bool Packed = false, bool Partial = false> constexpr int prep_kernel = 1 + Packed * 2 + Partial * 4;
struct Engine {
    int part_width, full_width, chosen;
    bool partial_grid(int K) const { return K == part_width; }
    bool packed_grid(int K) const { return K == full_width; }
    template <class... Rest> void klaunch(bool, int kernel, Rest...) { chosen = kernel; }
    void prep(int K, int grp) {
        int a = 0, mode = 0, n = 1024, st = 0;
""" + body + """
#undef PREP_GO
    }
    void attn(int K) {
""" + attn + """
    }
};
int main() {
    const int grps[] = {1, 2, 4, 8};
    for (int grp : grps) for (int K = 8; K <= 32; ++K) {
        Engine e{31, 32, 0};
        e.prep(K, grp);
        assert(e.chosen == (K == 31 ? 7 : K == 32 ? 3 : 1));
        e.chosen = 0;
        e.attn(K);
        assert(e.chosen == (K == 31 ? 7 : K == 32 ? 3 : 1));
    }
}
"""
        build(source, "prep")

    def test_single_row_layout(self):
        start = self.engine.index("if constexpr (Packed) {")
        body = between(self.engine, "        if constexpr (Partial) {", "        // Write the MMA", start)
        source = """
#include <cassert>
#include <cstddef>
#include <vector>
using u32 = unsigned;
struct { int y; } gridDim;
struct Args { int G; u32 *A; float *d8; int *sa; };
bool store(Args a, int k, int gg, int wd) {
    constexpr bool Partial = true;
    const int tid = wd, el = wd * 4, sum = -7 - wd;
    const float m = 127 * (2 + wd);
    const u32 word = gg * 32 + wd + 1;
""" + body.replace("return;", "return true;") + """
    return false;
}
int main() {
    for (int G : {40, 48, 136}) for (int n = 9; n < 128; ++n) {
        if (n % 16 == 0 || (n >= 17 && n <= 24)) continue;
        gridDim.y = n;
        std::vector<u32> words(n * G * 40);
        std::vector<float> scales(n * G * 4);
        std::vector<int> sums(n * G * 4);
        Args a{G, words.data(), scales.data(), sums.data()};
        for (int k = 0; k < n; ++k) {
            const bool last = n % 16 == 1 && k == n - 1;
            for (int g = 0; g < G; ++g) for (int w = 0; w < 32; ++w)
                assert(store(a, k, g, w) == last);
        }
        if (n % 16 != 1) continue;
        const int base = (n - 1) * G * 40;
        for (int i = 0; i < n * G * 40; ++i)
            assert(words[i] == (i >= base && i < base + G * 32 ? i - base + 1u : 0u));
        for (int i = 0; i < n * G * 4; ++i) {
            const bool suffix = i >= (n - 1) * G * 4;
            const int leader = 8 * (i % 4);
            assert(scales[i] == (suffix ? 2 + leader : 0) && sums[i] == (suffix ? -7 - leader : 0));
        }
    }
}
"""
        build(source, "single_row")

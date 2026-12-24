"""Compile the wide dispatch for both prefill layouts without a GPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class LocalGateTest(unittest.TestCase):
    def test_dispatch(self):
        source = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        start = source.index("#ifdef TR_PAIR_PREFILL\nstatic const int KMAX")
        layout = source[start:source.index("#endif", start) + len("#endif")]
        route = source.split("int nw = 8; wide_cfg(yrows, G, &nw);", 1)[1].split("#undef WIDE_GO", 1)[0]
        program = layout + """
#define WIDE_GO(TF,NW,LOCAL) { return NW == nw && TF == fragments && LOCAL == expected; }
bool check(int K, int nw, int cc, bool expected) {
    const int fragments = K <= 32 ? 4 : K <= 64 ? 8 : 16;
    {
""" + route + """
}
int main() {
#ifdef TR_PAIR_PREFILL
    static_assert(KMAX == 256);
#else
    static_assert(KMAX == 128);
#endif
    for (int K = 9; K <= 256; ++K)
        for (int nw : {4, 8})
            for (int cc = 70; cc <= 130; ++cc)
                if (!check(K, nw, cc, KMAX == 128 && cc == 103 && K >= 65 && K <= 128))
                    return 1;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "dispatch")
            for flags in ([], ["-DTR_PAIR_PREFILL"]):
                with self.subTest(flags=flags):
                    subprocess.run(["g++", "-std=c++17", *flags, "-x", "c++", "-", "-o", exe],
                                   input="#include <initializer_list>\n" + program, text=True, check=True)
                    subprocess.run([exe], check=True)

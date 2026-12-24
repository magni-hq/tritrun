"""Check per-library dynamic shared memory opt-in without a device."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"), "needs ELF and g++")
class LaunchAttributes(unittest.TestCase):
    def test_wide_opt_in(self):
        source = (Path(__file__).resolve().parents[1] / "src/engine.cu").read_text()
        # Preserve the actual method attributes and wide launch guard. Replace
        # the CUDA call with a counter and omit the device launch.
        before = source.split("    void launch_mvm(", 1)[0]
        attrs = before[before.rindex("\n    // F:"):]
        guard = source[source.index("#define WIDE_GO("):]
        guard = guard[:guard.index("mvm_wide_kernel<TF, NW><<<")] + "}\n"
        code = """
#include <cstddef>
static int requests;
#define CK(...) (++requests)
#define wide_smem(...) 75936
struct Engine {
""" + attrs + """
    void launch_mvm() {
""" + guard + """
        WIDE_GO(16, 8)
    }
};
extern "C" int run() {
    Engine e;
    e.launch_mvm();
    return requests;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "first.so"
            subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++",
                            "-", "-o", path], input=code, text=True, check=True)
            other = Path(tmp) / "second.so"
            shutil.copyfile(path, other)
            libs = [ctypes.CDLL(str(p), mode=ctypes.RTLD_LOCAL) for p in (path, other)]
            self.assertNotEqual(libs[0]._handle, libs[1]._handle)
            for _ in range(2):
                self.assertEqual([lib.run() for lib in libs], [1, 1])

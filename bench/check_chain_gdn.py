"""Run the production GDN arithmetic and launch selection on a CPU with C++20."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def extract(source):
    def function(start):
        i = source.index(start)
        return source[i:source.index("\n}", i) + 2] + "\n"

    kernels = "".join(function(start) for start in (
        "template <int KT, bool TR, bool PDL, bool SavePrefixes",
        "template<int Width>\n__global__ void chain_gdn_kernel",
        "__global__ void batch_gdn_kernel",
    ))
    i = source.index("static const bool carry =", source.index("void batch_recurrent("))
    dispatch = source[i:source.index("\n    }", i)]
    # Keep the grid, block size and arguments from each real launch.
    dispatch, count = re.subn(
        r"(chain_gdn_kernel<W>|batch_gdn_kernel)<<<(dim3\([^)]+\)), (\d+), 0, st>>>\(",
        r"launch(\1, \2, \3, ", dispatch)
    if count != 2:
        raise ValueError("expected two GDN launches")
    return kernels, dispatch


def main():
    kernels, dispatch = extract((ROOT / "src/engine.cu").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "kernels.hpp").write_text(kernels)
        (path / "dispatch.hpp").write_text(dispatch)
        binary = path / "check"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-pthread",
                        "-I", tmp, str(ROOT / "bench/chain_gdn_host.cpp"), "-o", binary],
                       check=True)
        for mode in (None, "0", "1"):
            env = os.environ.copy()
            env.pop("TR_BATCH_CHAIN_GDN", None)
            if mode is not None:
                env["TR_BATCH_CHAIN_GDN"] = mode
            subprocess.run([binary, str(int(mode == "1"))], env=env, check=True, timeout=90)


if __name__ == "__main__":
    main()

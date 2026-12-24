"""Grader test (l.158846): build and run the host-side BatchEog tests, so pytest covers the C++ mask header."""
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize("src", ["batch_mask.cpp", "batch_mask_gt.cpp"])
def test_batch_mask_host(tmp_path, src):
    exe = tmp_path / "t"
    subprocess.run(["g++", "-std=c++17", "-O0", "-o", str(exe), str(HERE / src)], check=True)
    subprocess.run([str(exe)], check=True)

"""Check that enabling paired prefill preserves every decode build target."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class BuildTargets(unittest.TestCase):
    def test_optional_prefill(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            nvcc = Path(temp) / "nvcc"
            nvcc.write_text("""#!/bin/sh
if [ "$1" = --version ]; then
    echo "Cuda compilation tools, release $CUDA_VERSION, test"
else
    printf '%s\\n' "$@"
fi
""")
            nvcc.chmod(0o755)
            for version in ("12.7", "12.8", "13.0"):
                for paired in ("0", "1", "invalid"):
                    with self.subTest(version=version, paired=paired):
                        env = dict(os.environ, PATH=temp + os.pathsep + os.environ["PATH"],
                                   CUDA_VERSION=version, TR_PAIR_PREFILL=paired)
                        proc = subprocess.run(["bash", "build.sh"], cwd=root, env=env,
                                              text=True, capture_output=True)
                        if paired == "invalid":
                            self.assertEqual(proc.returncode, 2)
                            self.assertFalse(proc.stdout)
                            continue
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        args = proc.stdout.splitlines()
                        self.assertEqual(args.count("-DTR_PAIR_PREFILL"), int(paired))
                        self.assertIn("arch=compute_90,code=compute_90", args)
                        for sm in (100, 120):
                            self.assertEqual(args.count(f"arch=compute_{sm},code=sm_{sm}"),
                                             int(version != "12.7"))

"""CUDA sampling over selected logit rows. The engine writes its logits into Sampler.rows, so they never leave the GPU."""
import ctypes as c
from pathlib import Path

import numpy as np


class Draw(c.Structure):
    _fields_ = [(key, c.c_double) for key in ("temperature", "top_p", "min_p", "uniform")]
    _fields_ += [("top_k", c.c_int), ("row", c.c_int)]


class Sampler:
    def __init__(self, capacity, vocab):
        self.capacity, self.vocab = capacity, vocab
        self.lib = c.CDLL(str(Path(__file__).resolve().parent / "tritrun/nucleus.so"))
        self.workspace = c.c_void_p()
        self.lib.draw_tokens.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(Draw), c.c_void_p]
        self.lib.load_rows.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        self.lib.sampler_rows.argtypes, self.lib.sampler_rows.restype = [c.c_void_p], c.c_void_p
        if self.lib.create_sampler(c.byref(self.workspace), capacity, vocab):
            self.close()
            raise RuntimeError("CUDA sampler initialization failed")
        self.rows = self.lib.sampler_rows(self.workspace)

    def close(self):
        if self.workspace:
            self.lib.release_sampler(self.workspace)
            self.workspace = self.rows = None

    def load(self, logits):
        """Fill the rows from the host, for checks against a CPU reference."""
        rows = np.ascontiguousarray(logits, dtype=np.float32)
        if not self.workspace or rows.ndim != 2 or rows.shape[1] != self.vocab:
            raise ValueError("invalid logits")
        if self.lib.load_rows(self.workspace, len(rows), self.vocab, rows.ctypes.data):
            raise RuntimeError("CUDA upload failed")

    def draw(self, rows, jobs):
        """One token per job, from the row of logits named for it."""
        n = len(jobs)
        if not self.workspace or not 1 <= n <= self.capacity or len(rows) != n:
            raise ValueError("invalid sampling batch")
        params = (Draw * n)(*(Draw(j.temperature, j.top_p, j.min_p, j.rng.random(), j.top_k, row)
                              for row, j in zip(rows, jobs, strict=True)))
        ids = np.empty(n, dtype=np.int32)
        status = self.lib.draw_tokens(self.workspace, n, self.vocab, params, ids.ctypes.data)
        if status or (ids < 0).any() or (ids >= self.vocab).any():
            raise RuntimeError("CUDA sampling failed")
        return ids.tolist()

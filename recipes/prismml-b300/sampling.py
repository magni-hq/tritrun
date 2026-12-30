"""CUDA sampling over selected logit rows."""
import ctypes as c
from pathlib import Path

import numpy as np


class Draw(c.Structure):
    _fields_ = [(key, c.c_double) for key in ("temperature", "top_p", "min_p", "uniform")]
    _fields_ += [("top_k", c.c_int), ("reserved", c.c_int)]


class Sampler:
    def __init__(self, capacity, vocab):
        self.capacity, self.vocab = capacity, vocab
        self.lib = c.CDLL(str(Path(__file__).resolve().parent / "tritrun/nucleus.so"))
        self.workspace = c.c_void_p()
        self.lib.draw_tokens.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p,
                                         c.POINTER(Draw), c.c_void_p]
        if self.lib.create_sampler(c.byref(self.workspace), capacity, vocab):
            self.close()
            raise RuntimeError("CUDA sampler initialization failed")

    def close(self):
        if self.workspace:
            self.lib.release_sampler(self.workspace)
            self.workspace = None

    def draw(self, logits, jobs):
        rows = np.ascontiguousarray(logits, dtype=np.float32)
        n = len(jobs)
        if not self.workspace or not 1 <= n <= self.capacity or rows.shape != (n, self.vocab):
            raise ValueError("invalid sampling batch")
        params = (Draw * n)(*(Draw(j.temperature, j.top_p, j.min_p, j.rng.random(), j.top_k, 0)
                              for j in jobs))
        ids = np.empty(n, dtype=np.int32)
        status = self.lib.draw_tokens(self.workspace, n, self.vocab, rows.ctypes.data,
                                      params, ids.ctypes.data)
        if status or (ids < 0).any() or (ids >= self.vocab).any():
            raise RuntimeError("CUDA sampling failed")
        return ids.tolist()

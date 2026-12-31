"""Verify nucleus draws against a CPU reference at small and full vocabulary widths."""
import random
from types import SimpleNamespace

import numpy as np

from sampling import Sampler


def reference(row, job, draw):
    ids = np.argsort(-row, kind="stable")[:job.top_k or len(row)]
    weights = np.exp((row[ids] - row[ids[0]]) / np.float32(job.temperature))
    weights[weights < job.min_p] = 0
    mass = np.cumsum(weights, dtype=np.float64)
    limit = np.searchsorted(mass, job.top_p * mass[-1], side="left")
    return int(ids[np.searchsorted(mass, draw * mass[limit], side="right")])


def verify(n, vocab, rounds):
    sampler = Sampler(n, vocab)
    try:
        for trial in range(rounds):
            scores = np.random.default_rng(trial).normal(0, 3, size=(n,vocab)).astype(np.float32)
            jobs = [SimpleNamespace(temperature=.7, top_p=(.95, .5, 1., .01)[i%4],
                                    top_k=7 if i%3 == 1 else 0, min_p=.05 if i%5 == 0 else 0.,
                                    rng=random.Random(trial*n+i)) for i in range(n)]
            rows = random.Random(trial).choices(range(n), k=n)      # any request may read any row
            expected = [reference(scores[row], job, random.Random(trial*n+i).random())
                        for i,(row,job) in enumerate(zip(rows, jobs))]
            sampler.load(scores)
            got = sampler.draw(rows, jobs)
            if got != expected:
                raise RuntimeError(f"sampler mismatch at width {vocab}, trial {trial}")
    finally:
        sampler.close()
    print(f"{n*rounds} draws matched at vocabulary width {vocab}")


if __name__ == "__main__":
    verify(128, 4097, 24)
    verify(32, 248320, 2)

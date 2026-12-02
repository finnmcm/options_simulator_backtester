"""Measurement primitive: warm-up + auto-calibrated repeated timing.

For fast operations (microseconds) a single ``perf_counter`` call is pure noise,
so each sample runs the callable an auto-calibrated ``number`` of times and
divides — the same idea as ``timeit`` — giving a stable per-call figure. We
report the median and spread across repeats, never a single run, so a benchmark
number carries its own measurement uncertainty.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TimingStats:
    repeats: int
    number: int          # inner-loop calls per sample (auto-calibrated)
    median_s: float
    min_s: float
    max_s: float
    stdev_s: float       # population stdev across the repeats

    def as_dict(self) -> dict:
        return asdict(self)


def measure(fn, *, repeats: int = 7, warmup: int = 1,
            min_batch_s: float = 0.05) -> TimingStats:
    """Time ``fn()`` (no args). Returns per-call statistics.

    ``number`` is grown until one batch takes at least ``min_batch_s`` so fast
    calls are measured against a meaningful interval; ``repeats`` independent
    batches then give the spread. ``warmup`` batches are discarded first (warm
    caches, JIT-less but import/first-touch effects gone).
    """
    number = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        if time.perf_counter() - t0 >= min_batch_s or number >= 1 << 30:
            break
        number *= 2

    for _ in range(warmup):
        for _ in range(number):
            fn()

    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        samples.append((time.perf_counter() - t0) / number)

    return TimingStats(
        repeats=repeats,
        number=number,
        median_s=statistics.median(samples),
        min_s=min(samples),
        max_s=max(samples),
        stdev_s=statistics.pstdev(samples) if repeats > 1 else 0.0,
    )

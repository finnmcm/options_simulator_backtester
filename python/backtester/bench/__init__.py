"""Performance benchmarking harness (measurement only — no optimization).

Measures the baseline the eventual C++ engine migration will be judged against:
where an experiment spends its time, pybind binding overhead, the C++ kernel vs
a NumPy reference, throughput scaling, and memory footprint. Results carry full
environment provenance (see ``runner.run_all`` / ``python -m backtester.bench``).
"""

from __future__ import annotations

from .provenance import capture_environment
from .reference import bsm_numpy
from .runner import format_summary, run_all
from .timing import TimingStats, measure

__all__ = [
    "measure",
    "TimingStats",
    "capture_environment",
    "bsm_numpy",
    "run_all",
    "format_summary",
]

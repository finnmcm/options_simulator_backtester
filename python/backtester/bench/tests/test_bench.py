"""Benchmark harness checks.

The load-bearing test is that the NumPy reference matches the C++ kernel — if it
didn't, the "C++ vs NumPy" comparison would be comparing against a wrong answer.
The rest are smoke tests on tiny workloads (timing values themselves aren't
asserted — they're machine-dependent).
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester import OptionType, price_all_array
from backtester.bench import bsm_numpy, capture_environment, measure
from backtester.bench import benchmarks as B


def test_measure_returns_sane_stats():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1

    stats = measure(fn, repeats=4, warmup=1, min_batch_s=0.001)
    assert stats.repeats == 4
    assert stats.number >= 1
    assert stats.median_s >= 0.0
    assert stats.max_s >= stats.min_s
    assert calls["n"] > 0  # the function was actually called


@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
def test_numpy_reference_matches_kernel(option_type):
    """The comparison baseline must be correct, or the speed comparison is moot."""
    rng = np.random.default_rng(0)
    S = rng.uniform(80, 120, (40, 7))
    t = rng.uniform(0.05, 1.0, (40, 7))
    sigma = rng.uniform(0.1, 0.5, (40, 7))
    K, r, q = 100.0, 0.02, 0.01

    ref = bsm_numpy(S, K, t, sigma, r, q, option_type)
    ker = price_all_array(S, K, t, sigma, r, q, option_type)
    for field in ("price", "delta", "gamma"):
        np.testing.assert_allclose(ref[field], ker[field], atol=1e-9, rtol=0)


def test_capture_environment_fields():
    env = capture_environment()
    for key in ("timestamp", "python", "numpy", "platform", "cpu_count"):
        assert key in env and env[key] is not None


def test_bench_functions_smoke():
    from backtester.mc import Config

    comp = B.bench_components(Config(n_paths=200, days=5), repeats=2)
    assert comp["pricings_per_s"] > 0
    assert comp["grid_footprint_mb"] > 0
    assert comp["experiment_total"]["median_s"] > 0

    kn = B.bench_kernel_vs_numpy(n_paths=200, days=5, repeats=2)
    assert kn["speedup_numpy_over_cpp"] > 0

    sc = B.bench_scaling(n_values=(100, 200), days=5, repeats=2)
    assert [r["n_paths"] for r in sc["rows"]] == [100, 200]
    assert all(r["paths_per_s"] > 0 for r in sc["rows"])

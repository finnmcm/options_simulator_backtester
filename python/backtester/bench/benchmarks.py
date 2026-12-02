"""The benchmark functions. Each returns a JSON-serializable dict.

They answer the five questions in the design proposal:
  1. where does an experiment spend its time?        -> bench_components
  2. pybind11 binding / marshalling overhead?         -> bench_binding_overhead
  3. is the C++ kernel faster than NumPy, and when?   -> bench_kernel_vs_numpy
  4. how does throughput scale with N?                -> bench_scaling
  5. memory footprint vs N?                           -> bench_components (footprint)

Measurement only — no optimization here.
"""

from __future__ import annotations

import numpy as np

from .. import OptionType, price_all, price_all_array
from ..mc import Config, generate_gbm_paths, run_experiment, run_paths
from .reference import bsm_numpy
from .timing import measure

# Default workload: the first experiment (CLAUDE.md).
DEFAULT = Config(n_paths=10_000, days=30)


def _grid_args(cfg: Config):
    """The pricing-grid inputs run_paths builds internally (days 0..D-1)."""
    paths = generate_gbm_paths(
        cfg.s0, cfg.drift, cfg.process_vol, cfg.dt, cfg.days, cfg.n_paths,
        seed=cfg.seed,
    )
    hedge_S = paths[:, : cfg.days]
    t_grid = np.arange(cfg.days, 0, -1) * cfg.dt
    return paths, hedge_S, t_grid


def bench_components(cfg: Config = DEFAULT, *, repeats: int = 7) -> dict:
    """Break an experiment into path-gen / pricing (C++) / accounting / stats.
    Accounting is derived as run_paths minus the pricing call it contains."""
    paths, hedge_S, t_grid = _grid_args(cfg)
    kw = dict(r=cfg.r, q=cfg.q, multiplier=cfg.multiplier,
              option_type=cfg.option_type, cost_per_share=cfg.cost_per_share)

    t_pathgen = measure(lambda: generate_gbm_paths(
        cfg.s0, cfg.drift, cfg.process_vol, cfg.dt, cfg.days, cfg.n_paths,
        seed=cfg.seed), repeats=repeats)
    t_price = measure(lambda: price_all_array(
        hedge_S, cfg.K, t_grid, cfg.market_iv, cfg.r, cfg.q, cfg.option_type),
        repeats=repeats)
    t_runpaths = measure(lambda: run_paths(paths, cfg.K, cfg.market_iv, cfg.dt,
                                           **kw), repeats=repeats)
    t_experiment = measure(lambda: run_experiment(cfg), repeats=repeats)

    cells = cfg.n_paths * cfg.days
    accounting_s = max(t_runpaths.median_s - t_price.median_s, 0.0)
    # Full-grid float64 footprint: 6 Greek arrays of N x D, plus the N x (D+1)
    # price path grid. Validates the PHASE_2.md estimate.
    footprint_mb = (6 * cells + cfg.n_paths * (cfg.days + 1)) * 8 / 1e6

    return {
        "workload": {"n_paths": cfg.n_paths, "days": cfg.days, "cells": cells},
        "path_gen": t_pathgen.as_dict(),
        "pricing_cpp": t_price.as_dict(),
        "run_paths": t_runpaths.as_dict(),
        "accounting_derived_s": accounting_s,
        "experiment_total": t_experiment.as_dict(),
        "pricings_per_s": cells / t_price.median_s,
        "paths_per_s": cfg.n_paths / t_experiment.median_s,
        "grid_footprint_mb": footprint_mb,
    }


def bench_kernel_vs_numpy(n_paths: int = 10_000, days: int = 30, *,
                          repeats: int = 7) -> dict:
    """C++ price_all_array vs the vectorized NumPy/SciPy reference on one grid."""
    cfg = Config(n_paths=n_paths, days=days)
    _, hedge_S, t_grid = _grid_args(cfg)
    args = (hedge_S, cfg.K, t_grid, cfg.market_iv, cfg.r, cfg.q, cfg.option_type)

    t_cpp = measure(lambda: price_all_array(*args), repeats=repeats)
    t_np = measure(lambda: bsm_numpy(*args), repeats=repeats)
    return {
        "cells": n_paths * days,
        "cpp": t_cpp.as_dict(),
        "numpy": t_np.as_dict(),
        "speedup_numpy_over_cpp": t_np.median_s / t_cpp.median_s,
    }


def bench_binding_overhead(*, repeats: int = 9) -> dict:
    """Isolate per-call pybind overhead: a scalar call, a 1-element batch (the
    fixed marshalling cost), and the amortized per-element cost at large N."""
    big = 200_000
    S = np.full(big, 100.0)
    one = np.array([100.0])
    a = dict(K=100.0, t=30 / 252, sigma=0.20, r=0.0, q=0.0)

    t_scalar = measure(lambda: price_all(100.0, 100.0, 30 / 252, 0.20, 0.0, 0.0,
                                         OptionType.Call), repeats=repeats)
    t_batch1 = measure(lambda: price_all_array(one, a["K"], a["t"], a["sigma"],
                       a["r"], a["q"], OptionType.Call), repeats=repeats)
    t_big = measure(lambda: price_all_array(S, a["K"], a["t"], a["sigma"],
                    a["r"], a["q"], OptionType.Call), repeats=repeats)
    return {
        "scalar_call_s": t_scalar.median_s,
        "batch1_call_s": t_batch1.median_s,
        "per_element_at_bigN_s": t_big.median_s / big,
        "big_n": big,
    }


def bench_scaling(n_values=(1_000, 10_000, 100_000, 1_000_000), days: int = 30,
                  *, repeats: int = 5) -> dict:
    """End-to-end throughput as N grows (fixed days)."""
    rows = []
    for n in n_values:
        cfg = Config(n_paths=n, days=days)
        t = measure(lambda c=cfg: run_experiment(c), repeats=repeats)
        rows.append({
            "n_paths": n,
            "median_s": t.median_s,
            "paths_per_s": n / t.median_s,
            "pricings_per_s": n * days / t.median_s,
        })
    return {"days": days, "rows": rows}

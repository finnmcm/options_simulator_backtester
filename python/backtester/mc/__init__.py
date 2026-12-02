"""Monte Carlo backtester — Phase 2 research layer.

Builds on the Phase 1 pricing kernel (``backtester.price_all_array``) to run a
daily delta-hedging strategy over simulated GBM paths and summarize the P&L
distribution. See PHASE_2.md for the full design and conventions.

So far: path generation only. The hedge/accounting engine and experiment
runner land in later increments.
"""

from __future__ import annotations

from .engine import (
    LedgerRow,
    PathsResult,
    SinglePathResult,
    run_paths,
    run_single_path,
)
from .experiment import (
    Comparison,
    Config,
    Results,
    format_comparison,
    format_summary,
    run_comparison,
    run_experiment,
)
from .paths import generate_gbm_paths, realized_volatility

__all__ = [
    "generate_gbm_paths",
    "realized_volatility",
    "run_single_path",
    "run_paths",
    "SinglePathResult",
    "PathsResult",
    "LedgerRow",
    "Config",
    "Results",
    "Comparison",
    "run_experiment",
    "run_comparison",
    "format_summary",
    "format_comparison",
]

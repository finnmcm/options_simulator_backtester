"""Experiment configuration, results, and the paired comparison runner (Phase 2).

Turns the loose ``generate_gbm_paths`` + ``run_paths`` pair into a reproducible,
self-describing experiment:

  * ``Config``       — a frozen dataclass that defines ONE case completely
                       (every assumption + seed). A run is reproducible from it.
  * ``Results``      — the P&L distribution, summary stats, and the analytical
                       expected-P&L cross-check; carries its Config and the full
                       data (nothing thrown away).
  * ``run_experiment`` — Config -> Results.
  * ``run_comparison`` — several Configs under COMMON RANDOM NUMBERS (shared
                       seed) -> a ``Comparison`` holding every case's Results plus
                       paired differences with their standard errors.

See PHASE_2.md. The three-case study (main 20/30, matched 20/20, reversed 30/20)
is three Configs sharing a seed, run through ``run_comparison``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import OptionType
from .engine import run_paths
from .paths import generate_gbm_paths

# 97.5th percentile of the standard normal: mean +/- Z95*SE is a 95% interval.
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Config:
    """Complete definition of one experiment case. Defaults are the first
    experiment's MAIN case (CLAUDE.md): ATM call, 30 days, IV 20% vs process
    30%, zero rates/dividends/drift, no costs, 10k paths."""

    s0: float = 100.0
    K: float = 100.0
    days: int = 30
    market_iv: float = 0.20       # IV used to price/hedge (the hedge delta)
    process_vol: float = 0.30     # true vol driving the simulated paths
    drift: float = 0.0
    r: float = 0.0
    q: float = 0.0
    multiplier: float = 100.0
    option_type: OptionType = OptionType.Call
    cost_per_share: float = 0.0
    n_paths: int = 10_000
    seed: int = 12345
    steps_per_day: int = 1        # observation steps per trading day. 1 = the
                                  # Phase 2 daily grid; Phase 3 uses 8 (intraday)
                                  # to separate observation from hedge frequency.

    @property
    def dt(self) -> float:
        """Year-fraction per observation step, derived from ``steps_per_day`` so
        the grid resolution and the clock stay consistent. Refining the grid
        (larger ``steps_per_day``) shrinks ``dt`` and lengthens ``n_steps`` while
        total time-to-expiry (``days/252``) is held fixed."""
        return 1.0 / (252.0 * self.steps_per_day)

    @property
    def n_steps(self) -> int:
        """Total GBM steps to expiry = ``days * steps_per_day``."""
        return self.days * self.steps_per_day

    @property
    def label(self) -> str:
        return f"iv{self.market_iv:g}/pv{self.process_vol:g}"


@dataclass(frozen=True)
class Results:
    """Outcome of one Config. Holds the full price grid and per-path arrays;
    summary statistics are computed on demand so they can't drift from the
    data. ``pnl``/``turnover``/``realized_vol``/``gamma_coeff`` are (N,) arrays;
    ``paths`` is (N, n_steps+1)."""

    config: Config
    paths: np.ndarray
    pnl: np.ndarray
    turnover: np.ndarray
    realized_vol: np.ndarray
    gamma_coeff: np.ndarray

    # --- P&L distribution ------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.pnl.size)

    @property
    def mean(self) -> float:
        return float(self.pnl.mean())

    @property
    def std(self) -> float:
        return float(self.pnl.std(ddof=1))

    @property
    def se(self) -> float:
        return self.std / np.sqrt(self.n)

    @property
    def ci95(self) -> tuple[float, float]:
        half = Z95 * self.se
        return (self.mean - half, self.mean + half)

    @property
    def loss_prob(self) -> float:
        return float((self.pnl < 0).mean())

    def quantiles(self, qs=(0.05, 0.50, 0.95)) -> np.ndarray:
        return np.quantile(self.pnl, qs)

    # --- diagnostics -----------------------------------------------------
    @property
    def mean_turnover(self) -> float:
        return float(self.turnover.mean())

    @property
    def mean_realized_vol(self) -> float:
        return float(self.realized_vol.mean())

    @property
    def std_realized_vol(self) -> float:
        return float(self.realized_vol.std(ddof=1))

    # --- analytical cross-check -----------------------------------------
    # Local expected hedged P&L ~ 0.5*M*sum Gamma_n*S_n^2*(sigma_proc^2 -
    # sigma_impl^2)*dt. This is a LOCAL approximation with discretization
    # residuals — it should agree with the simulated mean to within a small
    # bias, not exactly.
    @property
    def predicted_pnl_per_path(self) -> np.ndarray:
        gap = self.config.process_vol**2 - self.config.market_iv**2
        return self.gamma_coeff * gap

    @property
    def predicted_mean(self) -> float:
        return float(self.predicted_pnl_per_path.mean())

    @property
    def predicted_se(self) -> float:
        return float(self.predicted_pnl_per_path.std(ddof=1) / np.sqrt(self.n))


def run_experiment(config: Config) -> Results:
    """Generate paths for one Config and run the hedging strategy over them."""
    paths = generate_gbm_paths(
        config.s0, config.drift, config.process_vol, config.dt,
        config.n_steps, config.n_paths, seed=config.seed,
    )
    res = run_paths(
        paths, config.K, config.market_iv, config.dt,
        r=config.r, q=config.q, multiplier=config.multiplier,
        option_type=config.option_type, cost_per_share=config.cost_per_share,
    )
    return Results(
        config=config, paths=paths, pnl=res.pnl, turnover=res.turnover,
        realized_vol=res.realized_vol, gamma_coeff=res.gamma_coeff,
    )


@dataclass(frozen=True)
class Comparison:
    """Several cases run under common random numbers. ``cases[i]`` is the
    Results for input Config ``i``; paired differences are valid because all
    cases share the seed (same underlying shocks, aligned by path index)."""

    cases: list[Results]

    def paired_diff(self, i: int, j: int) -> tuple[float, float]:
        """Mean and standard error of (case i - case j) P&L, paired per path.

        Pairing cancels the shared-shock noise, so this resolves the difference
        far more tightly than comparing the two means independently."""
        diff = self.cases[i].pnl - self.cases[j].pnl
        mean = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(diff.size))
        return mean, se


def run_comparison(configs: list[Config]) -> Comparison:
    """Run several Configs and bundle them for paired comparison.

    Requires a shared seed, n_paths, and days across all configs — that is what
    makes the per-path pairing (common random numbers) valid. Raises otherwise."""
    if len({c.seed for c in configs}) != 1 or \
       len({c.n_paths for c in configs}) != 1 or \
       len({c.n_steps for c in configs}) != 1:
        raise ValueError(
            "paired comparison requires shared seed, n_paths, and grid shape "
            "(days * steps_per_day) — common random numbers"
        )
    return Comparison(cases=[run_experiment(c) for c in configs])


# --- text formatters for the research log --------------------------------
def format_summary(r: Results) -> str:
    """One-case summary block suitable for pasting into research_log.md."""
    c = r.config
    lo, hi = r.ci95
    q5, q50, q95 = r.quantiles()
    ot = "call" if c.option_type == OptionType.Call else "put"
    return (
        f"Case {c.label} | {ot} S0={c.s0:g} K={c.K:g} {c.days}d "
        f"cost={c.cost_per_share:g} | N={r.n} seed={c.seed}\n"
        f"  mean P&L    {r.mean:+9.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]   SE {r.se:.2f}\n"
        f"  loss prob   {r.loss_prob:6.1%}\n"
        f"  quantiles   p5 {q5:+.2f}   p50 {q50:+.2f}   p95 {q95:+.2f}\n"
        f"  turnover    ${r.mean_turnover:,.0f}  (mean/path)\n"
        f"  realized vol {r.mean_realized_vol:.3f} (sd {r.std_realized_vol:.3f})\n"
        f"  theory E[P&L] {r.predicted_mean:+9.2f}  (SE {r.predicted_se:.2f}) "
        f"[local gamma approx]"
    )


def format_comparison(cmp: Comparison) -> str:
    """Full comparison: each case summary, then the paired differences."""
    blocks = [format_summary(r) for r in cmp.cases]
    lines = ["\n".join(blocks), "", "Paired differences (common random numbers):"]
    for i in range(len(cmp.cases)):
        for j in range(i + 1, len(cmp.cases)):
            mean, se = cmp.paired_diff(i, j)
            li, lj = cmp.cases[i].config.label, cmp.cases[j].config.label
            lines.append(
                f"  {li} - {lj}:  {mean:+9.2f}  +/- {Z95 * se:.2f} (95%)  "
                f"[SE {se:.2f}]"
            )
    return "\n".join(lines)

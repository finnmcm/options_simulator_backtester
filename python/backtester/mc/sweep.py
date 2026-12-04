"""Cost-risk frontier harness for Phase 3.

Turns the per-path event loop (:mod:`loop <backtester.mc.loop>`) into the Phase 3
deliverable: each hedging policy traced as a curve in the plane

    x = std(final P&L)      (risk — the dispersion hedging controls)
    y = mean net P&L        (cost shows up as the downward pull)

A policy's curve is swept by varying its single knob (``N`` / ``band`` / ``c``);
policies are compared by **frontier dominance** (up-and-to-the-left), with no
scalar risk-aversion weight. See PHASE_3.md "The objective".

Design:
  * One :class:`~backtester.mc.experiment.Config` fixes the market, grid
    (``steps_per_day``), regime (``market_iv`` / ``process_vol``), cost level, and
    seed — i.e. ONE frontier's worth of shared assumptions.
  * ``run_frontier(config, policies)`` generates the paths **once** and runs every
    policy on those same paths, so every point on the frontier is compared under
    **common random numbers** — differences are the policy, not the dice.
  * Knob grids are **caller-provided** (a list of policy instances): the grids,
    cost levels, and seeds are the researcher's to pin, not this module's.

The grid-coupling fix lives here, not in the policies. ``FixedInterval`` counts
raw grid steps, so its meaning depends on the grid resolution; refining the
observation grid would silently change how often it hedges. ``fixed_every_days``
translates a **grid-independent** trader cadence ("hedge every k trading days")
into the right step count for this config's ``steps_per_day`` — so a frontier
stays comparable across grid resolutions. ``Threshold``/``Adaptive`` knobs
(share-equivalent band / scale) are already grid-independent in value; only their
*check frequency* follows the grid, which is the intended observation-frequency
effect.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .experiment import Config
from .loop import run_paths_loop
from .paths import generate_gbm_paths
from .policies import FixedInterval

# 97.5th percentile of the standard normal (matches experiment.py).
Z95 = 1.959963984540054


def fixed_every_days(days_between: float, steps_per_day: int) -> FixedInterval:
    """A ``FixedInterval`` whose cadence is grid-independent: hedge once every
    ``days_between`` trading days regardless of how fine the observation grid is.

    ``days_between`` may be fractional (0.5 = twice a day). The step count is
    ``round(days_between * steps_per_day)``, floored at 1 (can't skip below one
    step). With ``steps_per_day = 8``: ``fixed_every_days(1, 8)`` hedges every 8
    steps = once a day; ``fixed_every_days(0.5, 8)`` every 4 steps = twice a day.
    """
    n = max(1, round(days_between * steps_per_day))
    return FixedInterval(n)


@dataclass(frozen=True)
class FrontierPoint:
    """One policy's outcome on a shared set of paths — one point on a frontier."""

    policy_label: str
    mean: float            # mean net final P&L  (the y axis)
    std: float             # std of net final P&L  (the x axis / risk)
    se: float              # standard error of the mean
    loss_prob: float
    q05: float             # 5th percentile of P&L  (left tail)
    q50: float
    q95: float
    mean_cost: float       # mean total transaction cost / path
    mean_turnover: float   # mean dollar turnover / path
    mean_n_hedges: float   # mean policy-driven rebalances / path

    @property
    def ci95(self) -> tuple[float, float]:
        half = Z95 * self.se
        return (self.mean - half, self.mean + half)


@dataclass(frozen=True)
class Frontier:
    """All policies for one (regime, cost, seed), compared under common random
    numbers. ``config`` carries the shared assumptions; ``points[i]`` is the
    outcome of ``policies[i]`` passed to :func:`run_frontier`."""

    config: Config
    points: list[FrontierPoint]


def paths_for(config: Config) -> np.ndarray:
    """Generate the GBM paths a Config describes (the common random numbers for
    one frontier). Depends only on the process vol, grid, N, and seed — not on
    cost or market IV — so two Configs differing only in cost/IV share paths."""
    return generate_gbm_paths(
        config.s0, config.drift, config.process_vol, config.dt,
        config.n_steps, config.n_paths, seed=config.seed,
    )


def _point(policy, res) -> FrontierPoint:
    pnl = res.pnl
    n = pnl.size
    std = float(pnl.std(ddof=1))
    q05, q50, q95 = (float(x) for x in np.quantile(pnl, (0.05, 0.50, 0.95)))
    return FrontierPoint(
        policy_label=policy.label,
        mean=float(pnl.mean()),
        std=std,
        se=std / np.sqrt(n),
        loss_prob=float((pnl < 0).mean()),
        q05=q05, q50=q50, q95=q95,
        mean_cost=float(res.total_cost.mean()),
        mean_turnover=float(res.turnover.mean()),
        mean_n_hedges=float(res.n_hedges.mean()),
    )


def run_frontier(config: Config, policies) -> Frontier:
    """Run every policy in ``policies`` on one shared set of paths (CRN).

    The paths are generated once from ``config``; cost and market IV are taken
    from ``config`` and applied uniformly, so the only thing varying across the
    returned points is the policy. ``policies`` is any iterable of policy objects
    (typically one family swept over its knob grid, e.g.
    ``[Threshold(b) for b in bands]``, or several families to compare on one
    plot)."""
    paths = paths_for(config)
    points = []
    for policy in policies:
        res = run_paths_loop(
            paths, policy, config.K, config.market_iv, config.dt,
            r=config.r, q=config.q, multiplier=config.multiplier,
            option_type=config.option_type, cost_per_share=config.cost_per_share,
        )
        points.append(_point(policy, res))
    return Frontier(config=config, points=points)


def run_cost_sweep(base_config: Config, policies, cost_levels) -> list[Frontier]:
    """One :class:`Frontier` per cost level, all on the same seed/grid/regime.

    Repeats the frontier at each ``cost_per_share`` in ``cost_levels`` (PHASE_3.md
    "Cost sweep"). Because paths depend only on the seed/grid/process vol — not on
    cost — every level reuses byte-identical paths, so the frontiers are directly
    comparable (CRN across cost levels too)."""
    return [
        run_frontier(replace(base_config, cost_per_share=c), policies)
        for c in cost_levels
    ]


# --- text formatter for the research log ---------------------------------
def format_frontier(frontier: Frontier) -> str:
    """Compact table of one frontier, suitable for pasting into research_log.md.
    Rows are in the order ``policies`` was given (sweep from tight to loose for a
    readable curve)."""
    c = frontier.config
    header = (
        f"Frontier | {c.label} | S0={c.s0:g} K={c.K:g} {c.days}d "
        f"steps/day={c.steps_per_day} cost={c.cost_per_share:g} | "
        f"N={c.n_paths} seed={c.seed}"
    )
    col = (
        f"  {'policy':<22} {'mean':>9} {'std':>9} {'SE':>7} "
        f"{'loss%':>6} {'p5':>9} {'p95':>9} {'cost':>8} {'hedges':>8}"
    )
    rows = [
        f"  {p.policy_label:<22} {p.mean:>+9.2f} {p.std:>9.2f} {p.se:>7.2f} "
        f"{p.loss_prob:>6.1%} {p.q05:>+9.2f} {p.q95:>+9.2f} "
        f"{p.mean_cost:>8.2f} {p.mean_n_hedges:>8.1f}"
        for p in frontier.points
    ]
    return "\n".join([header, col, *rows])

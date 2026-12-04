"""Phase 3 frontier harness + the Config grid generalization.

Covers: the grid-independent fixed-interval cadence (the fix for the
observation-vs-hedge-frequency coupling), common random numbers across a
frontier, FrontierPoint stats vs direct NumPy, the monotone structure the
frontier rests on (tighter hedging -> more cost, less dispersion), the cost
sweep's monotone mean degradation, and that steps_per_day=1 still reproduces the
Phase 2 daily grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester.mc import (
    Adaptive,
    Config,
    FixedInterval,
    Threshold,
    fixed_every_days,
    paths_for,
    run_cost_sweep,
    run_frontier,
    run_paths_loop,
)


# ----------------------------------------------------------------------------
# Config grid generalization
# ----------------------------------------------------------------------------
def test_config_derives_dt_and_nsteps():
    daily = Config(days=30, steps_per_day=1)
    assert daily.dt == pytest.approx(1 / 252)
    assert daily.n_steps == 30

    intraday = Config(days=30, steps_per_day=8)
    assert intraday.dt == pytest.approx(1 / (252 * 8))
    assert intraday.n_steps == 240
    # total time-to-expiry is invariant to the grid resolution
    assert daily.n_steps * daily.dt == pytest.approx(intraday.n_steps * intraday.dt)


# ----------------------------------------------------------------------------
# Grid-independent hedge cadence (the coupling fix)
# ----------------------------------------------------------------------------
def test_fixed_every_days_translation():
    assert fixed_every_days(1, 8) == FixedInterval(8)     # daily on an 8/day grid
    assert fixed_every_days(0.5, 8) == FixedInterval(4)   # twice a day
    assert fixed_every_days(2, 8) == FixedInterval(16)
    assert fixed_every_days(1, 1) == FixedInterval(1)     # daily on a daily grid
    assert fixed_every_days(0.01, 1) == FixedInterval(1)  # floored at 1 step


def test_daily_cadence_is_grid_independent():
    """Hedging once per trading day fires the same number of times whether the
    observation grid is daily or 8x/day — the whole point of decoupling
    observation frequency from hedge frequency."""
    coarse = Config(days=30, steps_per_day=1, process_vol=0.30, n_paths=200, seed=4)
    fine = Config(days=30, steps_per_day=8, process_vol=0.30, n_paths=200, seed=4)

    r_coarse = run_paths_loop(
        paths_for(coarse), fixed_every_days(1, coarse.steps_per_day),
        coarse.K, coarse.market_iv, coarse.dt, cost_per_share=0.01,
    )
    r_fine = run_paths_loop(
        paths_for(fine), fixed_every_days(1, fine.steps_per_day),
        fine.K, fine.market_iv, fine.dt, cost_per_share=0.01,
    )
    # both hedge ~once per day over 30 days -> ~29 policy-driven rebalances
    assert r_coarse.n_hedges.max() == r_coarse.n_hedges.min() == 29
    assert r_fine.n_hedges.max() == r_fine.n_hedges.min() == 29


# ----------------------------------------------------------------------------
# run_frontier
# ----------------------------------------------------------------------------
def test_frontier_uses_common_random_numbers():
    """Every point on a frontier must be computed on the same paths; confirm by
    reproducing one point from the shared paths directly."""
    cfg = Config(steps_per_day=8, process_vol=0.30, n_paths=300, seed=8,
                 cost_per_share=0.01)
    policies = [Threshold(2.0), Threshold(10.0), Adaptive(1.0)]
    fr = run_frontier(cfg, policies)

    assert len(fr.points) == 3
    assert [p.policy_label for p in fr.points] == [p.label for p in policies]

    # Reconstruct the middle point from the same paths -> identical stats.
    shared = paths_for(cfg)
    res = run_paths_loop(shared, policies[1], cfg.K, cfg.market_iv, cfg.dt,
                         cost_per_share=cfg.cost_per_share)
    pt = fr.points[1]
    assert pt.mean == pytest.approx(float(res.pnl.mean()))
    assert pt.std == pytest.approx(float(res.pnl.std(ddof=1)))
    assert pt.mean_cost == pytest.approx(float(res.total_cost.mean()))
    assert pt.mean_n_hedges == pytest.approx(float(res.n_hedges.mean()))


def test_frontier_structure_cost_down_risk_up():
    """Sweeping threshold from tight to loose: cost falls and risk rises — the
    structural fact the frontier read relies on.

    Cost is near-deterministic in the hedge count, so it falls strictly. Risk
    (std) is NOT strictly monotone at the tight end: bands 0 and 2 both pin delta
    almost every step, so their dispersion is equal within sampling noise (the
    dominant variance there is the band-independent gamma-scalping P&L, not
    residual delta — a real plateau, not a bug). The robust claim is that the
    loose end carries clearly more risk than the tight end and the curve rises
    once the band is wide enough to let delta wander."""
    cfg = Config(steps_per_day=8, process_vol=0.30, n_paths=400, seed=3,
                 cost_per_share=0.01)
    bands = [0.0, 2.0, 5.0, 10.0, 25.0]
    fr = run_frontier(cfg, [Threshold(b) for b in bands])
    costs = [p.mean_cost for p in fr.points]
    stds = [p.std for p in fr.points]
    assert all(costs[i] > costs[i + 1] for i in range(len(costs) - 1))    # cost falls
    # loose end carries substantially more risk than the tight end
    assert stds[-1] > 1.4 * stds[0]
    # and the curve rises monotonically over the wide bands (past the plateau)
    assert all(stds[i] <= stds[i + 1] for i in range(2, len(stds) - 1))


# ----------------------------------------------------------------------------
# run_cost_sweep
# ----------------------------------------------------------------------------
def test_cost_sweep_degrades_mean_monotonically():
    """At a FIXED policy, raising cost_per_share can only lower mean net P&L
    (PHASE_3.md acceptance criterion 3 / exit criterion 3)."""
    cfg = Config(steps_per_day=8, process_vol=0.30, n_paths=400, seed=6)
    levels = [0.0, 0.01, 0.02, 0.05]
    frontiers = run_cost_sweep(cfg, [Threshold(5.0)], levels)
    assert len(frontiers) == len(levels)
    means = [fr.points[0].mean for fr in frontiers]
    assert all(means[i] >= means[i + 1] for i in range(len(means) - 1))
    # zero-cost frontier pays nothing; positive-cost ones do
    assert frontiers[0].points[0].mean_cost == 0.0
    assert frontiers[-1].points[0].mean_cost > 0.0


def test_cost_sweep_shares_paths_across_levels():
    """Paths depend on seed/grid/process-vol, not cost, so every cost level is
    CRN-comparable — confirm the generated paths are byte-identical."""
    cfg = Config(steps_per_day=8, n_paths=100, seed=1, cost_per_share=0.0)
    from dataclasses import replace
    a = paths_for(cfg)
    b = paths_for(replace(cfg, cost_per_share=0.05))
    assert np.array_equal(a, b)

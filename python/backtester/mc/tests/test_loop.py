"""Phase 3 event loop + policies.

The load-bearing test is the **equivalence anchor**: the new per-path event loop,
run with ``FixedInterval(1)`` (hedge every step), must reproduce the Phase 2
vectorized ``run_paths`` path-for-path. ``run_paths`` is itself anchored to the
hand-checked ``run_single_path`` oracle (see ``test_vectorized.py``), so matching
it transitively ties the branching loop to the hand-checkable reference. Until
this is green, no threshold/adaptive number can be trusted (PHASE_3.md exit
criterion 1).

The rest are policy unit tests (firing rules, the adaptive band formula, input
guards) and loop-internal consistency (batch vs single-path, monotone hedge count
in the knob).
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester import OptionType
from backtester.mc import (
    Adaptive,
    FixedInterval,
    StepContext,
    Threshold,
    generate_gbm_paths,
    run_path_loop,
    run_paths,
    run_paths_loop,
)

DT = 1.0 / 252.0
K = 100.0


# ----------------------------------------------------------------------------
# The equivalence anchor: FixedInterval(1) loop  ==  vectorized run_paths
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
@pytest.mark.parametrize("market_iv,process_vol", [(0.20, 0.30), (0.20, 0.20), (0.30, 0.20)])
@pytest.mark.parametrize("cost_per_share", [0.0, 0.015])
def test_fixed_interval_1_reproduces_run_paths(option_type, market_iv, process_vol, cost_per_share):
    """Hedge-every-step on the daily grid is exactly what run_paths does."""
    paths = generate_gbm_paths(100.0, 0.0, process_vol, DT, 30, 200, seed=2024)
    ref = run_paths(
        paths, K, market_iv, DT,
        option_type=option_type, cost_per_share=cost_per_share,
    )
    got = run_paths_loop(
        paths, FixedInterval(1), K, market_iv, DT,
        option_type=option_type, cost_per_share=cost_per_share,
    )
    np.testing.assert_allclose(got.pnl, ref.pnl, atol=1e-9, rtol=0)
    np.testing.assert_allclose(got.turnover, ref.turnover, atol=1e-7, rtol=0)
    np.testing.assert_allclose(got.total_cost, ref.total_cost, atol=1e-9, rtol=0)
    np.testing.assert_allclose(got.gamma_coeff, ref.gamma_coeff, atol=1e-9, rtol=0)
    np.testing.assert_allclose(got.realized_vol, ref.realized_vol, atol=1e-12, rtol=0)


def test_threshold_zero_band_also_reproduces_run_paths():
    """band=0 hedges whenever residual delta != 0, which (after the day-0 hedge)
    is every subsequent step the delta moved — i.e. every step. So Threshold(0)
    coincides with FixedInterval(1) and therefore with run_paths."""
    paths = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 200, seed=99)
    ref = run_paths(paths, K, 0.20, DT, cost_per_share=0.01)
    got = run_paths_loop(paths, Threshold(0.0), K, 0.20, DT, cost_per_share=0.01)
    np.testing.assert_allclose(got.pnl, ref.pnl, atol=1e-9, rtol=0)


# ----------------------------------------------------------------------------
# Loop-internal consistency
# ----------------------------------------------------------------------------
def test_batch_matches_single_path_loop():
    """run_paths_loop and run_path_loop share _account_path; confirm they agree."""
    paths = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 50, seed=5)
    policy = Threshold(3.0)
    batch = run_paths_loop(paths, policy, K, 0.20, DT, cost_per_share=0.02)
    for i, path in enumerate(paths):
        single = run_path_loop(path, policy, K, 0.20, DT, cost_per_share=0.02)
        assert single.pnl == pytest.approx(batch.pnl[i], abs=1e-12)
        assert single.n_hedges == batch.n_hedges[i]
        assert single.turnover == pytest.approx(batch.turnover[i], abs=1e-9)


def test_wider_threshold_hedges_less():
    """More-permissive bands fire fewer rebalances (monotone in the knob) — the
    structural fact the frontier sweep relies on."""
    paths = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 300, seed=11)
    counts = [
        run_paths_loop(paths, Threshold(b), K, 0.20, DT, cost_per_share=0.01).n_hedges.mean()
        for b in (0.0, 2.0, 5.0, 10.0, 25.0)
    ]
    assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))
    assert counts[0] > counts[-1]  # strictly fewer at the loose end


def test_ledger_structure():
    """Single-path ledger: D+1 rows, day 0 and expiry always 'hedged'/settled,
    net_delta ~0 right after any hedge, equity on day 0 ~0 by construction."""
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=3)[0]
    res = run_path_loop(path, Threshold(2.0), K, 0.20, DT, cost_per_share=0.0)
    assert len(res.ledger) == path.size
    assert res.ledger[0].day == 0 and res.ledger[0].hedged
    assert res.ledger[0].equity == pytest.approx(0.0, abs=1e-9)  # self-financing
    assert res.ledger[-1].day == path.size - 1
    assert res.ledger[-1].option_value == 0.0  # settled to cash
    # after a hedge fires, the book is delta-neutral (net_delta ~ 0 post-trade)
    M = 100.0
    for row in res.ledger[1:-1]:
        if row.hedged:
            assert row.delta * M + row.target_shares == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------
# Policy unit tests
# ----------------------------------------------------------------------------
def _ctx(step=1, net_delta=0.0, position_gamma=0.0, cost_per_share=0.0):
    return StepContext(
        step=step, net_delta=net_delta,
        position_gamma=position_gamma, cost_per_share=cost_per_share,
    )


def test_fixed_interval_fires_on_schedule():
    p = FixedInterval(4)
    fires = [p.should_hedge(_ctx(step=s)) for s in range(12)]
    assert fires == [s % 4 == 0 for s in range(12)]


def test_threshold_fires_outside_band():
    p = Threshold(5.0)
    assert not p.should_hedge(_ctx(net_delta=5.0))    # on the edge: hold
    assert not p.should_hedge(_ctx(net_delta=-5.0))
    assert p.should_hedge(_ctx(net_delta=5.0001))     # just outside: hedge
    assert p.should_hedge(_ctx(net_delta=-7.0))


def test_adaptive_band_formula_and_firing():
    c, kappa, pos_gamma = 2.0, 0.03, 4.0
    p = Adaptive(c)
    ctx = _ctx(net_delta=0.0, position_gamma=pos_gamma, cost_per_share=kappa)
    expected = c * (kappa * pos_gamma ** 2) ** (1.0 / 3.0)
    assert p.band(ctx) == pytest.approx(expected)
    # firing respects that band
    assert not p.should_hedge(_ctx(net_delta=expected * 0.99,
                                   position_gamma=pos_gamma, cost_per_share=kappa))
    assert p.should_hedge(_ctx(net_delta=expected * 1.01,
                               position_gamma=pos_gamma, cost_per_share=kappa))


def test_adaptive_band_widens_with_gamma_and_cost():
    p = Adaptive(1.0)
    base = p.band(_ctx(position_gamma=4.0, cost_per_share=0.01))
    assert p.band(_ctx(position_gamma=8.0, cost_per_share=0.01)) > base  # more gamma
    assert p.band(_ctx(position_gamma=4.0, cost_per_share=0.05)) > base  # more cost
    assert p.band(_ctx(position_gamma=4.0, cost_per_share=0.0)) == 0.0   # zero-cost limit


def test_policy_input_guards():
    with pytest.raises(ValueError):
        FixedInterval(0)
    with pytest.raises(ValueError):
        Threshold(-1.0)
    with pytest.raises(ValueError):
        Adaptive(-0.5)


def test_loop_rejects_bad_input():
    with pytest.raises(ValueError):
        run_paths_loop(np.zeros((5,)), FixedInterval(1), K, 0.20, DT)  # 1-D
    with pytest.raises(ValueError):
        run_path_loop(np.array([100.0]), FixedInterval(1), K, 0.20, DT)  # too short

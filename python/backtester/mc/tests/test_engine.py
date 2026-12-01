"""Single-path accounting reconciliation (PHASE_2.md Exit criterion 1).

The core check is an INDEPENDENT recompute of the final P&L, by a route that
shares no arithmetic with the cash-ledger loop:

    P&L = M*(payoff - C_0)                      # option: settled minus paid
          + sum_n h_n * (S_{n+1} - S_n)         # hedge: mark-to-market on holdings
          - total_cost

where h_n is the share quantity held from day n to day n+1 (the ledger's
target_shares on day n, and 0 after expiry). If the cash accounting has a sign,
ordering, or double-count bug, these two numbers diverge.

Plus the self-financing invariants: day-0 equity is exactly 0, and trading at
the current mark never jumps equity (only price moves and costs do).
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester import OptionType, price_all
from backtester.mc import generate_gbm_paths, run_single_path

DT = 1.0 / 252.0
K = 100.0
IV = 0.20
M = 100.0


def _independent_pnl(path, result, option_type=OptionType.Call):
    """Recompute final P&L via option + mark-to-market hedge, no cash ledger."""
    path = np.asarray(path, dtype=np.float64)
    D = path.size - 1
    C0 = result.ledger[0].option_price
    payoff = result.ledger[-1].option_price
    option_pnl = M * (payoff - C0)

    # h_n held from day n to n+1, for n = 0..D-1 (ledger rows 0..D-1).
    hedge_pnl = 0.0
    for n in range(D):
        h_n = result.ledger[n].target_shares
        hedge_pnl += h_n * (path[n + 1] - path[n])

    return option_pnl + hedge_pnl - result.total_cost


def test_day0_equity_is_zero():
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=1)[0]
    res = run_single_path(path, K, IV, DT)
    assert res.ledger[0].equity == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
@pytest.mark.parametrize("seed", [1, 2, 3, 7, 42])
def test_pnl_reconciles_independently(option_type, seed):
    path = generate_gbm_paths(100.0, 0.05, 0.30, DT, 30, 1, seed=seed)[0]
    res = run_single_path(path, K, IV, DT, option_type=option_type)
    assert res.pnl == pytest.approx(
        _independent_pnl(path, res, option_type), abs=1e-7
    )


def test_pnl_reconciles_with_costs():
    """The independent route includes total_cost, so it must still reconcile
    once stock-trade costs are switched on."""
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=11)[0]
    res = run_single_path(path, K, IV, DT, cost_per_share=0.01)
    assert res.total_cost > 0.0
    assert res.pnl == pytest.approx(_independent_pnl(path, res), abs=1e-7)


def test_rebalancing_at_mark_does_not_move_equity():
    """Self-financing: at each rebalance, equity just BEFORE the trade (old
    shares marked at today's price, plus today's option mark) equals equity
    just AFTER the trade, apart from the explicit cost. Only price moves and
    costs change equity."""
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=5)[0]
    res = run_single_path(path, K, IV, DT, cost_per_share=0.02)

    for n in range(1, len(res.ledger) - 1):  # rebalance days 1..D-1
        row = res.ledger[n]
        prev = res.ledger[n - 1]
        cash_before = row.cash + row.trade_shares * row.S + row.cost  # undo trade
        equity_before = cash_before + prev.target_shares * row.S + row.option_value
        assert row.equity == pytest.approx(equity_before - row.cost, abs=1e-9)


def test_ledger_shape_and_event_ordering():
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=9)[0]
    res = run_single_path(path, K, IV, DT)
    assert len(res.ledger) == 31              # days 0..30
    assert res.ledger[0].t == pytest.approx(30 * DT)
    assert res.ledger[-1].t == 0.0            # expiry
    assert res.ledger[-1].target_shares == 0.0  # liquidated, no hedge after
    assert np.isnan(res.ledger[-1].delta)     # delta undefined/unused at expiry
    # Expiry option mark is intrinsic, matching a direct settlement computation.
    SD = path[-1]
    assert res.ledger[-1].option_price == pytest.approx(max(SD - K, 0.0))


def test_deep_otm_call_expires_worthless_and_little_hedge():
    """Economic sanity: a call struck far above a low-vol path barely hedges,
    the option expires worthless, and the small loss ~ the premium paid."""
    path = generate_gbm_paths(100.0, 0.0, 0.05, DT, 30, 1, seed=3)[0]
    res = run_single_path(path, 200.0, IV, DT)  # strike 200, spot 100
    C0 = res.ledger[0].option_price
    assert res.ledger[-1].option_price == 0.0   # worthless at expiry
    assert res.pnl == pytest.approx(_independent_pnl(path, res), abs=1e-7)
    # Lost roughly the premium (tiny), not a large number.
    assert -M * C0 - 1.0 < res.pnl <= 0.0 + 1.0

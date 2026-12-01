"""Single-path delta-hedging accounting engine (Phase 2).

Walks ONE price path day by day under self-financing cash accounting, hedging
the option's delta at the market implied vol and settling to intrinsic at
expiry. This is the hand-checkable reference (PHASE_2.md Exit criterion 1) that
the vectorized multi-path engine must match later; clarity beats speed here, so
it loops in Python and calls the Phase 1 scalar ``price_all`` once per day.

Pinned event ordering (PHASE_2.md):
  day 0        : buy the option, set the initial hedge
  days 1..D-1  : reprice, rebalance the hedge to the new delta
  day D (expiry): settle the option to intrinsic, liquidate the stock,
                  and DO NOT trade the hedge (no hedge after expiry)

Sign / accounting conventions (PHASE_2.md):
  * one long option, signed quantity +1, contract multiplier ``M``.
  * a long call has positive delta, so the hedge holds ``-delta*M`` shares
    (short); the hedge delta uses the MARKET implied vol, not a process vol.
  * every trade moves cash by ``-trade_shares * S`` (buying costs cash); the
    option purchase costs ``M * C_0``. Costs are subtracted on top.
  * equity = cash + option_mark + stock_mark; day-0 equity is 0 by construction.
  * final P&L = ending cash (everything is liquidated to cash at expiry).

Cost model (first experiment uses 0): ``cost_per_share`` is a proportional cost
on each STOCK trade, charged on ``abs(trade_shares)``. Option-trade costs and
spreads are deliberately deferred to Phase 3 and are documented as omitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import OptionType, price_all


@dataclass(frozen=True)
class LedgerRow:
    """State after one day's actions. ``option_value``/``stock_value`` are
    current marks; at expiry both are 0 because everything is settled to cash."""

    day: int
    t: float             # years to expiry at this step
    S: float             # underlying price
    option_price: float  # per share: BSM mark (days 0..D-1) or intrinsic (day D)
    delta: float         # per share at market IV; NaN at expiry (no hedge)
    target_shares: float # hedge target after this step (held until next step)
    trade_shares: float  # shares traded this step (target - previous)
    cost: float          # cost charged this step
    cash: float
    stock_value: float
    option_value: float
    equity: float


@dataclass(frozen=True)
class SinglePathResult:
    pnl: float                 # final cash = ending equity (day-0 equity is 0)
    turnover: float            # dollar turnover: sum of abs(trade) * S over all trades
    total_cost: float
    ledger: list[LedgerRow]


def _intrinsic(S, K, option_type):
    if option_type == OptionType.Call:
        return max(S - K, 0.0)
    return max(K - S, 0.0)


def run_single_path(
    path,
    K,
    market_iv,
    dt,
    *,
    r=0.0,
    q=0.0,
    multiplier=100.0,
    option_type=OptionType.Call,
    cost_per_share=0.0,
):
    """Account one long option, delta-hedged daily, over a single price path.

    ``path`` is a 1-D sequence of length ``D + 1``: prices on days 0..D, where
    day D is expiry. Returns a :class:`SinglePathResult` with the final P&L and
    the full day-by-day ledger.
    """
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 1 or path.size < 2:
        raise ValueError("path must be 1-D with at least 2 entries (day 0..D)")
    D = path.size - 1
    M = float(multiplier)

    cash = 0.0
    shares = 0.0
    turnover = 0.0
    total_cost = 0.0
    ledger: list[LedgerRow] = []

    # --- Day 0: buy the option, set the initial hedge --------------------
    S0 = float(path[0])
    t0 = D * dt
    res0 = price_all(S0, K, t0, market_iv, r, q, option_type)
    cash -= M * res0.price                      # buy 1 contract
    target = -res0.delta * M                    # short delta*M shares
    trade = target - shares                     # == target (from flat)
    cost = cost_per_share * abs(trade)
    cash -= trade * S0 + cost
    shares = target
    turnover += abs(trade) * S0
    total_cost += cost
    ledger.append(LedgerRow(
        day=0, t=t0, S=S0, option_price=res0.price, delta=res0.delta,
        target_shares=shares, trade_shares=trade, cost=cost, cash=cash,
        stock_value=shares * S0, option_value=M * res0.price,
        equity=cash + M * res0.price + shares * S0,
    ))

    # --- Days 1..D-1: reprice and rebalance the hedge --------------------
    for n in range(1, D):
        S = float(path[n])
        t = (D - n) * dt
        res = price_all(S, K, t, market_iv, r, q, option_type)
        target = -res.delta * M
        trade = target - shares
        cost = cost_per_share * abs(trade)
        cash -= trade * S + cost
        shares = target
        turnover += abs(trade) * S
        total_cost += cost
        ledger.append(LedgerRow(
            day=n, t=t, S=S, option_price=res.price, delta=res.delta,
            target_shares=shares, trade_shares=trade, cost=cost, cash=cash,
            stock_value=shares * S, option_value=M * res.price,
            equity=cash + M * res.price + shares * S,
        ))

    # --- Day D: settle to intrinsic, liquidate stock, NO hedge trade -----
    SD = float(path[D])
    payoff = _intrinsic(SD, K, option_type)
    cash += M * payoff                          # cash settlement of the option
    trade = 0.0 - shares                        # liquidate the hedge to flat
    cost = cost_per_share * abs(trade)
    cash -= trade * SD + cost
    shares = 0.0
    turnover += abs(trade) * SD
    total_cost += cost
    ledger.append(LedgerRow(
        day=D, t=0.0, S=SD, option_price=payoff, delta=float("nan"),
        target_shares=0.0, trade_shares=trade, cost=cost, cash=cash,
        stock_value=0.0, option_value=0.0, equity=cash,
    ))

    return SinglePathResult(
        pnl=cash, turnover=turnover, total_cost=total_cost, ledger=ledger
    )

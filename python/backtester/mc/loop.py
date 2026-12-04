"""Per-path event-loop engine for Phase 3 (policy-driven delta hedging).

Phase 2's ``run_paths`` is vectorized because the fixed-daily hedge contains no
decisions. Threshold and adaptive hedging branch per path per step ("did *this*
path's net delta cross the band on *this* step?"), which cannot be array-
expressed — it needs a genuine per-path loop. This module is that loop, driven by
a pluggable :mod:`policy <backtester.mc.policies>` object.

Two entry points, same accounting core (``_account_path``), so they cannot drift:

  * ``run_path_loop``  — ONE path, returns the full day-by-day ledger. The
                         hand-checkable reference (mirrors ``run_single_path``).
  * ``run_paths_loop`` — a batch; prices the whole grid once with
                         ``price_all_array`` then runs the per-path branching loop
                         for the accounting. The research workhorse.

Why precomputing the price grid is exact, not an approximation: under constant
market IV with no vega feedback, each step's option price/delta/gamma depend only
on ``S`` and time-to-expiry, **not** on the hedge decisions. So pricing the grid
up front gives bit-identical numbers to pricing inside the loop; only the
branching + cash accounting is genuinely path-dependent, and that stays in the
Python loop. (The eventual C++ port is what makes the loop itself fast — see
PHASE_3.md "Honest benchmark framing": the comparison is C++ loop vs *this*
Python loop, never vs the vectorized ``run_paths``.)

Event ordering, signs, cost model, and expiry settlement are UNCHANGED from
Phase 2 (``engine.py``): day 0 buys the option and sets the initial delta-neutral
hedge unconditionally; days 1..D-1 consult the policy and hedge-to-zero when it
fires; day D settles to intrinsic, liquidates stock, and does not hedge. The only
change is that the daily rebalance is now gated by a policy instead of happening
every step — so ``FixedInterval(1)`` reproduces ``run_paths`` path-for-path (the
trust anchor; see tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import OptionType, price_all_array
from .paths import realized_volatility
from .policies import StepContext


@dataclass(frozen=True)
class LoopLedgerRow:
    """State after one step's actions, for the single-path reference.

    Extends the Phase 2 ``LedgerRow`` with the two quantities a policy acts on:
    ``net_delta`` (the book's residual exposure *before* any hedge this step) and
    ``hedged`` (whether the policy fired). At expiry ``option_value`` and
    ``stock_value`` are 0 because everything is settled to cash."""

    day: int
    t: float             # years to expiry at this step
    S: float             # underlying price
    option_price: float  # per share: BSM mark (days 0..D-1) or intrinsic (day D)
    delta: float         # per share at market IV; NaN at expiry (no hedge)
    net_delta: float     # option_delta*M + shares BEFORE hedging this step
    hedged: bool         # did the policy fire this step?
    target_shares: float # hedge holding after this step (held until next step)
    trade_shares: float  # shares traded this step
    cost: float          # cost charged this step
    cash: float
    stock_value: float
    option_value: float
    equity: float


@dataclass(frozen=True)
class SinglePathLoopResult:
    pnl: float             # final cash = ending equity (day-0 equity is 0)
    turnover: float        # dollar turnover: sum |trade| * S over all trades
    total_cost: float
    n_hedges: int          # policy-driven rebalances on steps 1..D-1 that fired
                           # (excludes the always-on day-0 hedge and expiry
                           #  liquidation)
    gamma_coeff: float     # 0.5*M*sum_n Gamma_n*S_n^2*dt (market IV), n=0..D-1
    ledger: list[LoopLedgerRow]


@dataclass(frozen=True)
class LoopResult:
    """Per-path outcomes for a batch (no ledgers — too large at scale). Every
    field is a ``(n_paths,)`` array aligned by path index; ``n_hedges`` is int."""

    pnl: np.ndarray
    turnover: np.ndarray
    total_cost: np.ndarray
    n_hedges: np.ndarray
    realized_vol: np.ndarray
    gamma_coeff: np.ndarray


def _intrinsic(S, K, option_type):
    if option_type == OptionType.Call:
        return max(S - K, 0.0)
    return max(K - S, 0.0)


def _account_path(
    S,
    price_row,
    delta_row,
    gamma_row,
    policy,
    *,
    M,
    K,
    dt,
    cost_per_share,
    option_type,
    build_ledger,
):
    """Account one long option, policy-hedged, over one precomputed path.

    ``S`` is the full ``(D+1,)`` price path (days 0..D). ``price_row``,
    ``delta_row``, ``gamma_row`` are the ``(D,)`` per-share BSM marks/Greeks at
    market IV for days 0..D-1 (day D is intrinsic settlement, never priced — this
    is why the t=0 ATM-kink NaN never arises). Returns a dict of scalar outcomes;
    the ledger is built only when ``build_ledger`` is True.

    This is the single source of truth for the accounting; both ``run_path_loop``
    and ``run_paths_loop`` call it, so they cannot diverge.
    """
    D = S.size - 1

    cash = 0.0
    shares = 0.0
    turnover = 0.0
    total_cost = 0.0
    n_hedges = 0
    gamma_accum = 0.0  # sum_n Gamma_n * S_n^2 over n=0..D-1; scaled at the end
    ledger: list[LoopLedgerRow] = [] if build_ledger else None

    # --- Day 0: buy the option, set the initial hedge (always) -----------
    S0 = float(S[0])
    C0 = float(price_row[0])
    d0 = float(delta_row[0])
    g0 = float(gamma_row[0])
    cash -= M * C0                               # buy 1 contract
    target = -d0 * M                             # delta-neutral: short delta*M
    trade = target - shares                      # == target (from flat)
    cost = cost_per_share * abs(trade)
    cash -= trade * S0 + cost
    shares = target
    turnover += abs(trade) * S0
    total_cost += cost
    gamma_accum += g0 * S0 * S0
    if build_ledger:
        ledger.append(LoopLedgerRow(
            day=0, t=D * dt, S=S0, option_price=C0, delta=d0,
            net_delta=d0 * M,          # before hedge (from flat)
            hedged=True, target_shares=shares, trade_shares=trade, cost=cost,
            cash=cash, stock_value=shares * S0, option_value=M * C0,
            equity=cash + M * C0 + shares * S0,
        ))

    # --- Days 1..D-1: consult the policy, hedge-to-zero when it fires -----
    for n in range(1, D):
        Sn = float(S[n])
        Cn = float(price_row[n])
        dn = float(delta_row[n])
        gn = float(gamma_row[n])
        gamma_accum += gn * Sn * Sn

        net_delta = dn * M + shares              # residual exposure before hedge
        ctx = StepContext(
            step=n, net_delta=net_delta,
            position_gamma=gn * M, cost_per_share=cost_per_share,
        )
        fire = policy.should_hedge(ctx)
        if fire:
            target = -dn * M
            trade = target - shares
            cost = cost_per_share * abs(trade)
            cash -= trade * Sn + cost
            shares = target
            turnover += abs(trade) * Sn
            total_cost += cost
            n_hedges += 1
        else:
            trade = 0.0
            cost = 0.0

        if build_ledger:
            ledger.append(LoopLedgerRow(
                day=n, t=(D - n) * dt, S=Sn, option_price=Cn, delta=dn,
                net_delta=net_delta, hedged=fire, target_shares=shares,
                trade_shares=trade, cost=cost, cash=cash,
                stock_value=shares * Sn, option_value=M * Cn,
                equity=cash + M * Cn + shares * Sn,
            ))

    # --- Day D: settle to intrinsic, liquidate stock, NO hedge -----------
    SD = float(S[D])
    payoff = _intrinsic(SD, K, option_type)
    cash += M * payoff
    trade = 0.0 - shares                         # liquidate the hedge to flat
    cost = cost_per_share * abs(trade)
    cash -= trade * SD + cost
    shares = 0.0
    turnover += abs(trade) * SD
    total_cost += cost
    if build_ledger:
        ledger.append(LoopLedgerRow(
            day=D, t=0.0, S=SD, option_price=payoff, delta=float("nan"),
            net_delta=float("nan"), hedged=False, target_shares=0.0,
            trade_shares=trade, cost=cost, cash=cash,
            stock_value=0.0, option_value=0.0, equity=cash,
        ))

    gamma_coeff = 0.5 * M * dt * gamma_accum
    return {
        "pnl": cash, "turnover": turnover, "total_cost": total_cost,
        "n_hedges": n_hedges, "gamma_coeff": gamma_coeff, "ledger": ledger,
    }


def _price_grid(paths, K, market_iv, dt, r, q, option_type):
    """Price days 0..D-1 at market IV for every path, in one batched call.

    Returns ``(price, delta, gamma)`` each ``(n_paths, D)``. Day D is intrinsic
    settlement and is deliberately never priced (avoids the t=0 ATM-kink NaN) —
    identical grid choice to ``run_paths`` (``engine.py``)."""
    D = paths.shape[1] - 1
    hedge_S = paths[:, :D]                        # (N, D), days 0..D-1
    t_grid = np.arange(D, 0, -1) * dt             # t_n = (D-n)*dt, n=0..D-1
    g = price_all_array(hedge_S, K, t_grid, market_iv, r, q, option_type)
    return g["price"], g["delta"], g["gamma"]


def run_path_loop(
    path,
    policy,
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
    """Policy-hedge one long option over a single price path (with ledger).

    ``path`` is a 1-D sequence of length ``D + 1`` (days 0..D, day D is expiry).
    The hand-checkable reference; returns a :class:`SinglePathLoopResult`."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 1 or path.size < 2:
        raise ValueError("path must be 1-D with at least 2 entries (day 0..D)")
    M = float(multiplier)
    price_row, delta_row, gamma_row = _price_grid(
        path[np.newaxis, :], K, market_iv, dt, r, q, option_type
    )
    out = _account_path(
        path, price_row[0], delta_row[0], gamma_row[0], policy,
        M=M, K=K, dt=dt, cost_per_share=cost_per_share,
        option_type=option_type, build_ledger=True,
    )
    return SinglePathLoopResult(
        pnl=out["pnl"], turnover=out["turnover"], total_cost=out["total_cost"],
        n_hedges=out["n_hedges"], gamma_coeff=out["gamma_coeff"],
        ledger=out["ledger"],
    )


def run_paths_loop(
    paths,
    policy,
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
    """Batch per-path event loop under one policy.

    ``paths`` is an ``(n_paths, D + 1)`` array (days 0..D, day D is expiry).
    Prices the whole grid once, then runs the branching accounting loop per path.
    With ``FixedInterval(1)`` this must reproduce ``run_paths`` path-for-path — the
    equivalence trust anchor. Returns a :class:`LoopResult`."""
    paths = np.asarray(paths, dtype=np.float64)
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths must be 2-D with at least 2 columns (day 0..D)")
    N = paths.shape[0]
    M = float(multiplier)

    price_grid, delta_grid, gamma_grid = _price_grid(
        paths, K, market_iv, dt, r, q, option_type
    )

    pnl = np.empty(N, dtype=np.float64)
    turnover = np.empty(N, dtype=np.float64)
    total_cost = np.empty(N, dtype=np.float64)
    n_hedges = np.empty(N, dtype=np.int64)
    gamma_coeff = np.empty(N, dtype=np.float64)

    for i in range(N):
        out = _account_path(
            paths[i], price_grid[i], delta_grid[i], gamma_grid[i], policy,
            M=M, K=K, dt=dt, cost_per_share=cost_per_share,
            option_type=option_type, build_ledger=False,
        )
        pnl[i] = out["pnl"]
        turnover[i] = out["turnover"]
        total_cost[i] = out["total_cost"]
        n_hedges[i] = out["n_hedges"]
        gamma_coeff[i] = out["gamma_coeff"]

    return LoopResult(
        pnl=pnl, turnover=turnover, total_cost=total_cost, n_hedges=n_hedges,
        realized_vol=realized_volatility(paths, dt), gamma_coeff=gamma_coeff,
    )

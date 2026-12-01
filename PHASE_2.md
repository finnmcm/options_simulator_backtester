# Phase 2 — Minimum Viable Monte Carlo Backtester

**Status:** design approved, not yet implemented.
**Scope guardrail:** one underlying, one long European call, fixed-interval daily delta hedge, synthetic GBM paths, constant market implied volatility, frictionless immediate fills, cash-settled expiry. **Python/NumPy engine only** — no C++ simulator, no threshold/adaptive hedging (Phase 3), no IV repricing / jumps / fat tails / multiple legs (Phase 4), no historical data (Phase 5). This is the Phase 2 exit gate that must be reviewed before those are built.

---

## What I'm building

A Monte Carlo engine that answers one question: **what is the P&L distribution of buying one call and delta-hedging it daily, when the stock actually moves more (or less) than its price implies?**

Five artifacts:

1. **A GBM path generator** — produces a reproducible grid of simulated underlying prices from a single seed.
2. **A hedge-and-accounting engine** — walks each path day by day, pricing the option and its delta with the Phase 1 kernel, rebalancing a stock hedge, and tracking cash under self-financing accounting.
3. **An experiment runner** — takes one explicit config object, returns the P&L distribution plus summary statistics and diagnostics.
4. **A test suite** (pytest) that *proves* the pieces, each with a stated check and tolerance (see Exit criteria): GBM return moments against their targets within a few standard errors, single-path ledger reconciliation to floating-point precision, and the predicted ordering of mean P&L across the three vol cases via paired differences.
5. **An analysis notebook** producing the P&L distribution plots and the three-case comparison.

### Proposed repo layout (Phase 2 additions only — no empty scaffolding)

```
backtester/
├── python/backtester/
│   ├── mc/
│   │   ├── paths.py        # GBM path generation
│   │   ├── engine.py       # hedge loop + self-financing accounting
│   │   ├── experiment.py   # Config in → Results out, summary stats
│   │   └── tests/          # pytest: moments, single-path ledger, 3-case direction
├── notebooks/              # 02_delta_hedge_mc.ipynb
└── experiments/
    └── research_log.md     # the first end-to-end experiment record
```

Nothing is added to the C++ tree. `benchmarks/` stays deferred to Phase 6.

---

## The core architecture decision: Python/NumPy, not C++ (for this phase)

The fixed-interval daily hedge contains **no path-dependent branching** — every day does the same three operations (reprice, recompute the hedge target, true up the shares). That means the whole `N × (D+1)` grid can be priced and accounted with array math over the entire batch at once, calling the existing `price_all_array` batch pricer. No per-path Python loop is needed.

This is the deliberate order CLAUDE.md asks for ("establish a baseline before optimizing," "do not move research into C++ without a demonstrated reason"):

- It produces the research result fastest and is trivial to hand-check.
- It becomes the **correctness reference** that validates the C++ engine when we build it.
- The C++ core earns its place in **Phase 3**, when threshold/adaptive hedging introduces per-path branching that does not vectorize and where a Python loop would actually hurt.

The architecture table in CLAUDE.md lists the event loop as C++; building it there now is the rejected alternative. It was rejected because it means writing the harder version before there is any reference to check it against, for a strategy simple enough not to need it yet.

**Memory footprint (batched, not streamed).** The grid is held in RAM, not streamed. One repricing of the full grid at `N = 10,000`, `D = 30` is `N·(D+1) ≈ 3.1·10⁵` float64 cells per array, and `price_all_array` returns six Greek arrays — roughly `3.1·10⁵ × 8 bytes × 6 ≈ 15 MB` per repricing, a few multiples of that with broadcast input copies, times three cases run in sequence. That is trivially fine on a laptop. If `N` is later scaled past ~10⁶, the escape hatch is to chunk paths into batches rather than re-architect — the accounting is per-path independent, so a chunk loop is a drop-in.

---

## How it works

### 1. Path generation

Exact-solution geometric Brownian motion in log form (no discretization error):

```
S_{n+1} = S_n · exp( (μ − ½·σ_p²)·dt + σ_p·√dt·Z_n )
```

- `Z_n` are independent standard-normal draws.
- `μ = 0` (zero drift), `dt = 1/252` (one trading day), `D = 30` steps.
- `σ_p` is the **process volatility** — the input controlling how much the stock actually moves.

**Seeding.** A single seed initializes one NumPy `Generator` (`default_rng(seed)`), which produces one long stream of draws. The draw matrix is shaped `(N, D)` — one row per path, one column per day. Different paths consume different slices of the same stream; the whole run reproduces from that one seed. A separate seed is **not** picked per path (nearby seeds can produce correlated streams; one stream sliced into chunks is the clean way to get independent paths).

**Realized vs process volatility.** `σ_p` is the input. Each path's *realized* volatility — the actual jumpiness it happened to produce — is an outcome that scatters around `σ_p`. We record realized vol per path as a diagnostic, never feed it back into pricing.

### 2. Time grid

Time-to-expiry on day `n` is `t_n = (D − n)/252`, ticking `30/252 → 0`. The simulation clock and the option's maturity both count in trading days with the same 252 convention, so nothing misaligns. Decay (theta) and realized movement (gamma) trade off against each other as this clock runs down — that tug-of-war is the mechanism under study.

### 3. The strategy and its accounting

One long European call, contract multiplier `M = 100`, signed quantity `+1`. The hedge **delta is computed at the market implied volatility (σ_m = 20%)**, not the process vol — this is the price-consistent delta, and it is a named, load-bearing decision. A long call has positive delta, so the hedge is a *short* stock position.

Self-financing cash accounting (mark = executable price under the frictionless immediate-fill assumption; stock multiplier = 1):

**Day 0** (`S_0 = 100`, `t_0 = 30/252`), price the call → value `C_0`, delta `δ_0`:
- Buy the option: `cash −= M·C_0`
- Set the hedge to `H_0 = −δ_0·M` shares: `cash −= H_0·S_0`
- Starting equity `E_0 = cash + M·C_0 + H_0·S_0 = 0` **by construction** (the cash raised/spent exactly offsets the marks). This zero is a built-in sanity check.

**Days 1…29** (close of day `n`, `S_n`, `t_n = (30−n)/252`), price → `C_n`, `δ_n`:
- New hedge target `H_n = −δ_n·M`
- Rebalance trade `ΔH = H_n − H_{n−1}`: `cash −= ΔH·S_n` (plus costs, zero for the first experiment)
- Equity `E_n = cash + M·C_n + H_n·S_n`; P&L-to-date `= E_n` (since `E_0 = 0`)

**Day 30** (expiry, `t = 0`, `S_30`):
- Settle the option to intrinsic: `cash += M·max(S_30 − K, 0)`; remove the option
- Liquidate the stock: `cash += H_29·S_30`
- **No hedge trade on the expiry day.** Final equity is all cash; **final P&L = ending cash**.

That gives 30 price moves, 30 hedge points (day-0 setup + 29 rebalances), one settlement. The "no hedge after expiry" ordering is pinned explicitly because the off-by-one there silently corrupts P&L.

### 4. The expected-result check (research cross-check, not the accounting)

The exact P&L is the cash ledger above. As an independent cross-check, with IV held fixed the per-step hedged P&L is approximately `M·[θ·dt + ½·Γ·(dS)²]`, and in expectation this collapses to:

```
E[ total P&L ] ≈ Σ_n  ½ · M · Γ_n · S_n² · (σ_p² − σ_m²) · dt
```

So **process vol above implied ⇒ positive expected P&L**, matched ⇒ ~zero, implied above process ⇒ negative. Individual paths still lose: the realized squared moves are random, and daily (not continuous) hedging leaves gamma P&L uncaptured. The dispersion is expected, not a bug. This decomposition is a local approximation with residuals — it never replaces the exact ledger.

### 5. Config and results are explicit objects

One frozen `Config` dataclass holds every assumption in one visible place: start price, strike, days, market IV, process vol, drift, rate, dividend, path count, seed, multiplier, costs. One `Results` object returns the array of final P&Ls plus:

- **Mean P&L** and its Monte Carlo uncertainty: standard error `= std / √N`, reported as `mean ± 1.96·SE`.
- **Loss probability** `P(P&L < 0)`.
- **Quantiles** (5th / 50th / 95th).
- **Turnover** (summed `|ΔH_n|·S_n`) and realized cost.
- **Per-path realized vol**, as a diagnostic.

For the three-case comparison, the runs reuse the **same seed and the same draws** (common random numbers), so differences are paired and low-variance — any difference comes from the vol change, not from different dice.

### 6. Single-path ledger mode

The engine can emit the full day-by-day table for one path — price, delta, target shares, trade, cash, equity — so the accounting can be reconciled by hand. This is a named exit criterion, so it is built in from the start, not bolted on.

### 7. The first experiment (specified in CLAUDE.md)

`S_0 = K = 100`, 30 trading days, zero drift/rates/dividends, one long call (M = 100), initial delta hedge + daily rebalancing, **no costs**, seed fixed, `N ≈ 10,000` paths. Three runs, everything else held identical:

| Run | Market IV (σ_m) | Process vol (σ_p) | Prediction |
|-----|-----------------|-------------------|------------|
| Main | 20% | 30% | mean P&L > 0 |
| Matched (control) | 20% | 20% | mean P&L ≈ 0 |
| Reversed (mirror) | 30% | 20% | mean P&L < 0 |

---

## Why it's built this way

- **Python-first:** the strategy has no branching, so it vectorizes cleanly over the whole grid; this is the fastest path to the result and the reference that will validate the Phase 3 C++ engine. CLAUDE.md explicitly blesses a slower reference path before optimization.
- **Config/Results objects, not loose arguments:** every economic assumption sits in one printable place, so a run reproduces from a single artifact and nothing hides in a default.
- **Hedge at market IV:** the classic result is about hedging at the *price-consistent* delta; naming this decision prevents a silent, favorable substitution of the process vol.
- **Frozen IV by construction:** switching off the vega channel isolates the gamma-vs-decay mechanism so the result is attributable to one thing. It also makes this a *conservative* test of buying cheap volatility — in reality IV would likely correct upward and add profit we are deliberately setting aside.
- **Explicit event ordering + day-0 equity = 0 + single-path ledger:** three independent guards against the sign/off-by-one/double-count accounting bugs that would otherwise masquerade as research findings.
- **Common random numbers for the three cases:** makes the comparison a paired test, so the vol effect is not drowned in sampling noise.

---

## Limitations to keep honest

- **Constant IV** means zero vega P&L by construction — no market repricing, which real markets would do. (Phase 4.)
- **GBM** has no jumps, fat tails, or volatility regimes; realized moves are lognormal by assumption. (Phase 4.)
- **Frictionless immediate fills**, zero costs in the first experiment — no spread, slippage, or borrow. Costs are wired in but set to zero. (Phase 3 sweeps them.)
- **Daily hedging is a modeling choice, not an optimum** — the discretization dispersion is a feature we measure, not something minimized here. (Phase 3 compares frequencies.)
- **One option, European, cash-settled.** No portfolios, no early exercise, no skew/term structure.

"The matched case broke even" confirms the *accounting* is sound. It says nothing about whether the *modeling assumptions* are realistic — that is later-phase territory.

---

## Exit criteria

(From CLAUDE.md, reported with uncertainty bands, not exact-equality assertions. Each criterion states a concrete check and tolerance so "passes" is not a judgment call.)

1. **Single-path ledger reconciles.** The engine's final P&L for one chosen path equals an independently coded day-by-day recompute to within ~`1e-9` (floating-point noise only), and the day-0 equity is `0` to the same precision. This is an exact-arithmetic check, not a statistical one.
2. **GBM moments and reproducibility.** Across the `N` paths, the sample mean per-step log-return and its sample variance match the targets `(μ − ½σ_p²)·dt` and `σ_p²·dt` within `|measured − target| < 3·SE` (SE from the sample itself). Two runs with the same seed produce bit-identical paths.
3. **Matched case brackets zero.** For the 20/20 run, the 95% confidence interval `mean ± 1.96·SE` on final P&L contains `0`. (A large, tight interval that excludes zero signals an accounting bug, not an economic finding.)
4. **Predicted ordering, paired.** Using common random numbers across the three runs, the paired differences satisfy `main (20/30) > matched (20/20) > reversed (30/20)`, each separation significant at roughly `2·SE` on the paired difference. Paired SE is used because it cancels the shared-path noise and resolves the means far more cheaply than three independent runs.

Discrete hedging creates dispersion even when the expected P&L is zero — do not require every path to be profitable. Do not implement Phase 3 until this is reviewed.

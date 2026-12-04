# Phase 3 — Hedging Research: Cost vs Risk

**Status:** design draft. One thing is deliberately left open for Finn to own
before implementation: the research **hypothesis** (which policy dominates and
why). A first draft lives in `hypothesis_hedge.md` and still needs to be promoted
into `research_log.md` as Experiment 2 before the sweep runs. The **adaptive band
shape is now decided** (`band = c·(κ·Γ²)^⅓` — see §4 and Resolved decisions).
Everything else below is agreed.

**Scope guardrail:** one underlying, one long European call, synthetic GBM paths,
constant market implied volatility, cash-settled expiry — all inherited from
Phase 2. What Phase 3 adds: a **finer (intraday) time grid**, a **per-path event
loop with pluggable hedging policies** (fixed-interval / threshold / adaptive),
**transaction costs turned on and swept**, and the **C++ port of the event loop**
measured against the Python version. Still out of scope (later phases): IV
repricing / vega P&L, jumps / fat tails / vol regimes, multiple legs, historical
data. No single scalar objective and no risk-aversion parameter are introduced —
the comparison is a cost–risk frontier.

---

## The research question

> On identical GBM paths, how do fixed-interval, threshold-band, and adaptive
> delta-hedging trade off transaction cost against P&L variance — and does any
> policy's cost–risk frontier **dominate** the others? Does the ranking survive
> moving from a zero-edge (market IV = process vol, 20/20) to a positive-edge
> (20/30) regime?

Phase 2 hedged once a day at zero cost and found the clean gamma-vs-decay result.
That setup hides the decision a real trader faces, because with zero cost hedging
more often is strictly better — tighter delta, less dispersion, same mean, no
tradeoff. **Turning costs on creates the tension:** hedge more → tighter delta →
less variance → but more trades → more cost eating the mean; hedge less → save
cost → but carry residual delta between rebalances → more variance. Phase 3 is
about locating and explaining that tradeoff.

### Why the objective must be risk-aware (the load-bearing framing)

"Maximize mean net P&L" has **no interior optimum**, so it cannot be the
objective. In the matched regime expected *gross* P&L is ~0 regardless of hedge
frequency, so net mean = −E[cost], which falls monotonically as you hedge more —
the mean-maximizing policy is *never hedge*. In the positive-edge regime the
gamma edge `½·Σ Γ·S²·(σ_p²−σ_m²)·dt` is roughly **frequency-independent in
expectation**, so net mean ≈ edge − cost(frequency), still monotonically
decreasing in frequency. In both regimes the benefit of hedging shows up in the
**variance/dispersion**, not the mean. Hence risk must be in the objective, and
we measure it as the **standard deviation of final P&L**.

---

## The objective: a cost–risk frontier (no scalar weight)

Every policy is plotted as a curve in the plane

```
x = std(final P&L)         (risk — the dispersion hedging controls)
y = mean net final P&L     (cost shows up here as the downward pull)
```

Each policy traces its own curve by sweeping its single knob:

- **fixed-interval** sweeps `N` (hedge every `N` observation steps),
- **threshold** sweeps the band half-width,
- **adaptive** sweeps the overall band scale (shape held fixed — see below).

As a policy hedges harder it moves **left** (less risk) and **down** (cost eats
the mean). A policy **dominates** another if its curve sits **up-and-to-the-left**
— i.e. at any given risk level it delivers higher mean net P&L. Cost is never its
own axis; it *is* the downward pull on `y`. The result is a picture (one frontier
per policy per regime), read by dominance, not a single p-value.

No risk-aversion weight `λ` and no risk budget are chosen — that was a deliberate
decision to avoid defending an arbitrary number. If a single "winner" is wanted
later, a `λ` or budget can be laid over the frontier, but the frontier itself is
the deliverable.

---

## Concept notes (read this if the frontier logic gets fuzzy)

These are the conceptual sticking points worked through while designing the
phase, written plainly so they can be re-explained later.

### 1. Gross vs net P&L — the source of the whole tradeoff

Split P&L into **gross** (before costs) and **net** (gross − costs).

| | mean | variance |
|---|---|---|
| **gross** (before costs) | ~**constant** in hedge frequency | **↓** with more hedging |
| **net** (costs on) | **↓** with more hedging (cost drag) | **↓** with more hedging |

- Hedging more often does **not** change average *gross* profit — in the matched
  world it's ~0 either way, in the positive-edge world it's ~the gamma edge
  either way. What it changes is **variance** (tighter delta → less dispersion).
  This is exactly the Phase 2 (zero-cost) picture: hedge more → same mean, lower
  variance → strictly better → no tradeoff.
- **Costs are what make the mean depend on frequency.** Cost scales with the
  number of trades and is a near-deterministic drag, so it comes straight off the
  mean: `net_mean = gross_mean − E[cost]`, and `E[cost]` grows with frequency.
  Variance is essentially unaffected by costs (a near-constant charge adds no
  spread). So turning costs on is the *only* reason net mean starts falling as you
  hedge more — and that falling mean vs falling variance is the tug-of-war.

If you ever build the objective on **gross** profit by mistake, the tradeoff
vanishes (costs never enter → the optimizer just hedges maximally to kill
variance). The objective must be **net**.

### 2. What the frontier is — the two corners and the curve

Sweep a policy's knob from tight-hedging to loose-hedging and plot
`(x = std of P&L, y = mean net P&L)`. You trace a curve between two corners:

- **Hedge least** (wide band / rarely): fewest trades → least cost drag →
  **highest net mean**, but residual delta runs free → **highest variance**.
  (upper-right corner)
- **Hedge most** (tight band / every step): most trades → most cost →
  **lowest net mean**, but delta pinned → **lowest variance**. (lower-left corner)

The curve joining them is the **frontier**. Because both net mean and std move
monotonically with the band, every band setting is a point on this curve.

### 3. There is no single "maximum" on one frontier

Every point on a policy's frontier is **Pareto-optimal**: you cannot gain mean
without accepting more variance, nor shed variance without giving up mean. So the
curve has no intrinsic peak. To collapse it to one "best" point you must supply a
preference — **how much variance is a dollar of profit worth (the `λ`)** — and
then the "maximum" is where the frontier is tangent to that slope. Steep `λ`
(risk-averse) picks a point near the tight-hedge corner; shallow `λ` picks one
near the loose-hedge corner. Change the appetite, the "maximum" slides along the
curve. **The frontier is the answer; the single "maximum" is a question you
answer on top of it by declaring a `λ`** — which is exactly why the deliverable is
the whole curve, not a point.

### 4. The real finding is across-policy dominance, not a per-curve max

We trace **three** frontiers — fixed, threshold, adaptive. The Phase 3 question is
**which policy's entire curve sits up-and-to-the-left of the others.** If
threshold's frontier dominates fixed's, then at *every* risk level threshold earns
more net profit — a conclusion that holds **regardless of which `λ` anyone picks.**
That dominance is the research result. The per-curve "maximum" is only where a
particular trader with a particular risk appetite would choose to sit *on the
winning curve*.

### 5. How to find points on the frontier — sweep, not a fancy optimizer

- **Single-knob policies (what we're building).** Each policy has one scalar knob
  (N, band width, adaptive scale `c`), and net mean and std are **monotone** in
  it, so the frontier is traced by a plain **sweep** over a grid of knob values.
  The sweep gives the whole curve, and any `λ`-optimum falls out as the tangent —
  for *every* `λ` at once. No search needed.
- **Hitting a target risk level.** The one clean use of **binary search /
  bisection** is *inverting the monotone* `std(knob)` curve to find the band that
  gives a chosen `std` — useful for lining policies up at equal risk for a fair
  comparison.
- **Why not simulated annealing / CMA-ES / Bayesian opt here.** They are for
  rugged, multimodal, high-dimensional spaces. A 1-D, smooth, unimodal knob is the
  easiest case there is; a heavy stochastic optimizer would be slower, would chase
  the Monte Carlo sampling noise (the objective is an *estimate*), and would throw
  away the curve we need anyway. They only earn their place behind a genuinely
  **multi-parameter** adaptive policy — and that is exactly where overfitting
  explodes, so the fresh-seed out-of-sample check becomes the main event, not a
  formality. The interesting question there stops being "can the optimizer find a
  good in-sample policy" (it always can) and becomes "does it survive
  out-of-sample." Any such search must use **net** P&L, **common random numbers**,
  and enough paths to control the noise.

---

## What I'm building

1. **A finer GBM grid** — same `generate_gbm_paths`, just more steps per day
   (intraday observation). No new path code; `dt`/`n_steps` already parameterize it.
2. **A per-path event-loop engine** — walks each path step by step, marks the
   book, measures net delta, and asks a **policy** object whether to trade. This
   is the new core; it exists because threshold/adaptive branch per path and do
   not vectorize.
3. **Three policy objects** — `FixedInterval`, `Threshold`, `Adaptive`, each a
   small rule answering "hedge now, and to what target?".
4. **A sweep + frontier harness** — runs each policy across its knob range under
   common random numbers, in both regimes, and emits the `(std, mean)` points
   that form each frontier, plus turnover/cost/tail diagnostics.
5. **A C++ port of the event loop** (bindings + the branching loop), validated
   against the Python engine and **benchmarked against it** — the Phase 3
   engineering deliverable.
6. **Tests** (pytest + GoogleTest) and an **analysis notebook** producing the
   frontier plots and the dominance read.

### Repo layout (Phase 3 additions only)

```
backtester/
├── python/backtester/mc/
│   ├── policies.py        # FixedInterval / Threshold / Adaptive rules
│   ├── loop.py            # per-path event-loop engine (Python oracle)
│   ├── sweep.py           # knob sweeps → frontier points, both regimes, CRN
│   └── tests/             # loop-vs-run_paths equivalence, policy unit tests
├── cpp/
│   ├── include/bsm/        # event-loop + policy headers
│   ├── src/                # C++ event loop
│   └── bindings/           # expose the batch loop to Python
├── notebooks/             # 04_hedging_frontier.ipynb
└── experiments/
    └── research_log.md     # Experiment 2 record (hypothesis is Finn's)
```

---

## The core architecture decision: a per-path C++ event loop

Phase 2's `run_paths` is **vectorized** — it applies the same three operations to
every path on every step with array math — and that is only possible because the
fixed-daily hedge contains **no decisions**. Threshold and adaptive hedging
introduce **path-dependent branching**: "did *this* path's net delta cross the
band on *this* step?" Every path answers differently at different times, so the
work cannot be expressed as uniform array ops. It needs a genuine per-path loop.

This is the trigger CLAUDE.md has been deferring the C++ event loop to all along.

**Honest benchmark framing.** The migration is **not** justified by pricing
throughput. The committed baseline (`benchmarks/baseline.json`) shows the C++
batch pricer is ~0.86× NumPy here — i.e. NumPy is marginally *faster* for the
vectorized pricing workload. So the C++ win is specifically the **branching
per-path loop**, where a Python loop pays interpreter overhead per step per path
and cannot vectorize. The correct before/after yardstick is therefore:

> **Python per-path branching loop (`loop.py`) vs the C++ event loop.**

NOT "C++ vs the Phase 2 vectorized engine" — the vectorized engine cannot run a
branching policy at all, so comparing against it would be a misleading speedup.

**Build staging** (CLAUDE.md: "establish a baseline before optimizing", "slower
reference path is acceptable"):

1. Write the policies and the event loop in **Python first** — slow, but it is
   the correctness oracle and produces the research answer.
2. **Validate** it against the existing `run_paths` on a fixed-interval config
   that both can run: they must agree path-for-path (the Phase 2 reconciliation
   role, reused).
3. **Port** the loop to C++, validate it reproduces the Python loop path-for-path,
   then **benchmark** the two. The speedup is the Phase 3 engineering result.

The research can be completed on the Python loop alone; the C++ port is the
engineering milestone layered on a correct, understood reference — not a
prerequisite for the findings.

---

## How it works

### 1. Finer grid: observation frequency vs hedge frequency

The grid moves below daily so we can **separate market observation from
hedging**. Proposed: **8 steps/day** (~hourly) over 30 days = **240 observation
steps**, `dt = 1/(252·8)`. Observation frequency is the grid resolution — how
often a policy *may* act. Hedge frequency is how often it *chooses* to. That
separation is what makes a threshold policy (observe every step, trade on need)
comparable to a fixed-interval one (trade on a clock). The GBM generator already
takes arbitrary `dt`/`n_steps`, so this is a parameter, not new code.

### 2. The per-path event loop

For each path, iterate observation steps `0 … D` (`for` over a fixed grid — never
a float `while(t != 0)`):

- **Day 0:** buy the option (`cash −= M·C_0`), set the initial hedge to
  delta-neutral (`shares = −δ_0·M`), pay cost on the shares traded.
- **Steps 1 … D−1:** reprice the option **at market IV**, compute the book's net
  delta, hand the state to the policy, and if it says trade, move `shares` to the
  policy's target and pay per-share cost on `|Δshares|`.
- **Step D (expiry):** settle the option to intrinsic, liquidate the stock, pay
  cost on the liquidation, and **do not hedge after expiry**. Final P&L = ending
  cash. (Same pinned event ordering as Phase 2, `engine.py:140`.)

Accounting, signs, and the cost rule are **unchanged** from Phase 2 — this is the
same self-financing ledger, now driven by a policy instead of hedging
unconditionally.

### 3. "Delta risk" is the net delta of the whole book

The quantity a policy tests is the book's residual directional exposure:

```
net_delta = option_delta·M + current_shares
```

In Phase 2 we re-set `shares = −δ·M` every day, so `net_delta` snapped back to ~0
constantly and never drifted. With a threshold the shares stay put between
hedges while `option_delta` keeps moving with `S`, so `net_delta` wanders — and
that drift, the real exposure carried between trades, is exactly what the policy
watches. Letting it wander (instead of zeroing it every step) is the whole point
of Phase 3.

### 4. The three policies

Each policy answers one question per step — *hedge now, and to what target?*

- **FixedInterval(N):** trade when `step_index % N == 0`; ignores delta entirely.
  `N = 1` reproduces hedge-every-step; large `N` approaches hedge-once. (Phase 2's
  daily hedge is the special case `N = 8` on the 8-steps/day grid.)
- **Threshold(band):** trade when `|net_delta| > band`; ignores the clock. Trades
  on need, not time.
- **Adaptive(c):** a threshold whose band **widens with dollar-gamma and cost**:
  `band = c·(κ·Γ²)^⅓`, where `κ = cost_per_share` and `Γ` is the position gamma at
  market IV, sweeping only the overall scale `c`. This is the Whalley–Wilmott
  (1997) optimal no-trade-band shape specialized to our per-share flat cost and
  variance objective (see §Adaptive band, below). It **widens near expiry**
  automatically (ATM gamma blows up as `τ→0`, so `Γ^{2/3}→∞`) and **widens as
  fees rise** (`κ^{1/3}`); keeping `κ` explicit lets one `c` hold across the whole
  cost sweep. `Γ` is computed from the market-IV pricing kernel — no process vol,
  no future info — so it stays inside the no-oracle rule.

**When a policy fires, it hedges to zero** (back to delta-neutral,
`shares = −δ·M`), not to the band edge. Hedge-to-zero is the clean default; the
band-edge variant is a named alternative we are deliberately not starting with.

### 5. Cost model (per-share flat, swept)

`cost = cost_per_share · |Δshares|` on every stock trade — the model already in
`engine.py:109`, interpreted as half-spread + per-share fees. Phase 3 turns it on
and **sweeps `cost_per_share`** across a range so each policy's frontier is traced
at several cost levels (the frontier shifts and the policy ranking may change with
cost — that dependence is part of the research). Proportional-to-notional costs
are a possible later generalization, not used here.

### 6. Where the adaptive band comes from

The adaptive band `band = c·(κ·Γ²)^⅓` is the **Whalley–Wilmott (1997)** optimal
no-trade-band result, specialized to our cost model and objective. The published
result (Whalley & Wilmott, *Mathematical Finance* 7:307–324), for *proportional*
cost rate `c_prop` and exponential utility with risk aversion `λ`, is

```
band half-width = ( 3·c_prop·S·Γ² / (2λ) )^⅓     [proportional cost + utility]
```

Derivation (scaling form), redone for **our** per-share flat cost `κ` and variance
objective. Between hedges the net delta `D` drifts as `dD = Γ·dS` with
`dS = σS·dW`, so `D` is a random walk of volatility `v = ΓσS`.
- **Cost rate:** a walk of volatility `v` crosses `±band` at rate `∼ v²/band²`;
  each crossing trades `∼band` shares at flat cost `κ` ⟹ `cost rate ∝ κ(ΓσS)²/band`.
- **Risk rate:** carrying residual delta up to `±band` adds P&L variance at rate
  `∝ band²·(σS)²`.
- **Balance** `cost rate + λ·risk rate`: the shared `(σS)²` factors out (so `S`
  and `σ` cancel), leaving `κΓ²/band + λ·band²`, minimized at
  `band³ ∝ κΓ²/λ` ⟹ **`band ∝ (κ·Γ²)^⅓`**.

Two honesty notes, both recorded so the equation never sits unexamined:
1. **It reproduces the published formula.** Redoing the same balance with
   *proportional* cost (`κ·S` per share) puts the lone `S` back exactly where
   Whalley–Wilmott have it — `(c_prop·S·Γ²)^⅓` — which is the cross-check that the
   method is theirs, not invented. Under *flat* cost the `S` legitimately drops.
2. **It is an asymptotic scaling law, not a proven discrete-grid optimum.** It
   assumes small costs, continuous observation, and absorbs all constants and the
   `λ`/utility-vs-variance mismatch into the swept scale `c`. So we treat
   `(κ·Γ²)^⅓` as the *principled shape* and let the **frontier comparison be the
   empirical test** of whether it actually dominates a constant threshold. If it
   does not, re-deriving the exponents for the discrete hard-band case is the next
   step.

---

## Experiment design

- **Two regimes, both run:** matched **20/20** (zero edge — isolates the pure
  cost-vs-risk mechanism, gross mean ~0) and positive-edge **20/30** (a real
  gamma edge — shows how the optimum shifts when hedging also protects P&L you
  actually expect to keep).
- **Common random numbers.** All policies and all knob settings run on the **same
  paths** (shared seed), so every difference on the frontier is the policy, not
  the dice — the same CRN discipline as the Phase 2 three-vol comparison.
- **Out-of-sample discipline (the overfitting guardrail).** Phase 3 is the first
  place tuning happens, so: trace and pick each policy's knob on one seed's paths,
  then **confirm the dominance ranking on a fresh, independent seed**. A frontier
  that reorders out-of-sample is fitting noise. The objective (cost–risk frontier,
  std as risk) is fixed **before** any sweep is run.
- **Cost sweep.** Repeat the frontier at several `cost_per_share` levels, in both
  regimes.

---

## Why it's built this way

- **Per-path loop, not vectorized:** branching policies have per-path decisions
  that cannot be array-expressed; the loop is the honest structure and the C++
  port's reason to exist.
- **Policies as pluggable objects:** CLAUDE.md's "don't hardcode a strategy into
  the simulator" — fixed/threshold/adaptive are rules the engine consumes, not
  branches baked into it.
- **Frontier, no `λ`:** avoids defending an arbitrary risk-aversion number;
  dominance is a stronger, harder-to-game claim than beating a scalarized score.
- **Both regimes:** matched shows the mechanism with nothing else moving;
  positive-edge gives it P&L meaning.
- **Out-of-sample confirmation:** the first phase where a tuned parameter could
  masquerade as a finding; the fresh-seed check is the guard.
- **Honest benchmark target:** comparing the C++ loop to the Python *loop* (not
  the vectorized engine) is the only speedup claim the baseline supports.

---

## Limitations to keep honest

- **Constant IV** still means zero vega P&L — no repricing. (Phase 4.)
- **GBM** — no jumps, fat tails, or vol regimes; the dispersion is lognormal by
  assumption. (Phase 4.)
- **Per-share flat cost only** — no proportional/notional component, no spread
  dynamics, no borrow or financing. One cost structure, swept in level.
- **One option, European, cash-settled** — no portfolios, no skew/term structure.
- **8 steps/day is still discrete** — it is a finer approximation of continuous
  observation, not continuous. The grid resolution is itself a modeling choice and
  the dispersion depends on it.
- A dominant frontier **in this model** is not a claim about real markets; it is a
  claim about this cost/vol/gamma setup.

---

## Exit criteria

(Reported with uncertainty bands and paired differences where statistical, exact
reconciliation where arithmetic — same discipline as Phase 2.)

1. **Loop reconciles with the vectorized engine.** On a fixed-interval config both
   `run_paths` and the new `loop.py` can run, their per-path P&L agrees to ~`1e-9`
   (floating-point noise only). This is the trust anchor for every branching run.
   **[DONE — `FixedInterval(1)` reproduces `run_paths`; see `test_loop.py`.]**
2. ~~**C++ loop reconciles with the Python loop.**~~ **[DESCOPED — see below.]**
3. **Costs degrade monotonically.** With costs on, mean net P&L falls as hedging
   intensifies within each policy — confirming the mean has no interior optimum
   and the tradeoff lives in the variance (the framing this phase rests on).
4. **A frontier exists and is read by dominance.** Each policy traces a
   `(std, mean net P&L)` curve; the dominance comparison between policies is
   stated with paired (CRN) differences, in both regimes.
5. **Out-of-sample ranking holds.** The dominance ordering chosen on the tuning
   seed is reproduced on a fresh seed; any reordering is reported as a
   null/negative result, not hidden.
6. ~~**C++ port is faster than the Python loop.**~~ **[DESCOPED — see below.]**

### Scope change (2026-12-04): C++ port dropped

Criteria 2 and 6 — the **C++ port of the event loop and its benchmark** — are
**descoped** at Finn's decision. Rationale: the port's value here was a language/
systems exercise, and Finn already has strong C++/systems background, so it adds
little educational benefit relative to the research. This removes **only the
engineering/benchmark milestone**; the research is unaffected because PHASE_3.md
always specified the research runs on the Python loop alone (the C++ port was a
layer on top, not a prerequisite). The Python `loop.py` is now the production
engine for Phase 3. Consequence: no "C++ vs Python loop" speedup will be reported;
the honest-benchmark discussion in the "core architecture decision" section stands
as rationale that *was* considered but is not being executed. If a performance
milestone is wanted later it can be revived as its own task.

**Remaining exit criteria for Phase 3: 1 (done), 3, 4, 5** — all delivered by the
frontier experiment in `04_hedging_frontier.ipynb`, interpreted by Finn and
recorded in `research_log.md`.

Do not implement Phase 4 until this is reviewed.

---

## Open decisions (Finn's, before implementation)

1. **The hypothesis.** Which policy do you predict dominates, in which regime, and
   why? Does threshold beat fixed (trade on need vs on the clock)? Does the
   gamma/cost-adaptive band beat a constant threshold — and does its "widen when
   gamma is high" behavior add anything beyond the automatic effect that a
   constant band already hedges more when gamma rises? A first draft is in
   `hypothesis_hedge.md`; promote it into `research_log.md` as Experiment 2,
   written before the sweep — your prediction and reasoning, not mine.

---

## Resolved decisions

- **Adaptive band shape — DECIDED.** `band = c·(κ·Γ²)^⅓` (swept scale `c`),
  deliberately widening with gamma (⟹ near expiry) and with cost — the
  Whalley–Wilmott (1997) band specialized to our flat cost + variance objective
  (derivation in §6). Explicitly **not** `c·√τ` (tighten-near-expiry), which Finn
  rejected: a fine grid + constant band already catches delta swings, and the
  cost-worth-it question near expiry calls for *widening*, not tightening. The
  band keys on **dollar-gamma, not the clock**, so it does not over-widen when the
  option is near expiry but far from the money (gamma low there). Valid because in
  this experiment vol and strike are fixed, so high gamma ⟺ near expiry and near
  the money.
- **Fee variation — DECIDED (Version A).** `cost_per_share` is **constant within a
  run** and swept across runs; the band's `κ^{1/3}` term is what "takes changing
  fees into account," letting one `c` span the whole cost sweep. Fees do **not**
  vary within a path.

## Parked for Phase 4

- **Time-varying / state-dependent fees + a fee-reactive band (Version B).**
  Letting `cost_per_share` move *within* a path (e.g. spreads widening in stressed
  conditions) so the band reacts in real time is realistic and well-motivated, but
  it requires a new intraday cost model — a market-frictions extension that
  belongs in Phase 4, not here. You cannot test an intra-path fee-reactive band
  without first making fees vary intra-path.

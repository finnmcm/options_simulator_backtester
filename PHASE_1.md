# Phase 1 — Pricing & Cross-Language Foundation

**Status:** design approved, not yet implemented.
**Scope guardrail:** pricing kernel only. No market paths, portfolio, execution, or strategy. This is the Phase 1 exit gate that must be reviewed before the simulator is built.

---

## What I'm building

A single deliverable: **a validated, pure options-pricing kernel in C++, callable from Python, with proof of correctness and a demo notebook.** Five artifacts:

1. A C++20 math kernel: European call/put pricing and analytical Greeks under generalized Black–Scholes–Merton (with `r` and `q`), plus implied-vol inversion.
2. Build system: CMake for the native build, scikit-build-core + `pyproject.toml` for `pip install -e .`.
3. A pybind11 module exposing the kernel to Python — scalar functions, a vectorized NumPy path, and a `PricingResult` struct.
4. A test suite (GoogleTest in C++, pytest across the binding) that *proves* correctness rather than asserting it.
5. A Jupyter notebook demonstrating price and Greek sensitivities.

### Proposed repo layout (Phase 1 only — no empty scaffolding)

```
backtester/
├── cpp/
│   ├── include/bsm/      # pricing.hpp, greeks.hpp, iv.hpp — the math kernel
│   ├── src/              # implementations
│   ├── tests/            # GoogleTest: parity, finite-diff, bounds, edge cases
│   └── bindings/         # pybind11 module (bsm_cpp)
├── python/backtester/    # thin Python package wrapping the extension
│   └── tests/            # pytest: binding sanity + scipy cross-check
├── notebooks/            # 01_pricing_and_greeks.ipynb
├── CMakeLists.txt
├── pyproject.toml        # scikit-build-core
└── README.md
```

`benchmarks/` and `experiments/` are intentionally deferred — Phase 1 doesn't need them, and empty dirs are debt.

---

## How it works

### The math

For underlying `S`, strike `K`, time-to-expiry `t` (years), vol `σ`, rate `r`, dividend yield `q`:

```
d1 = [ln(S/K) + (r − q + σ²/2)·t] / (σ·√t)
d2 = d1 − σ·√t
Call = S·e^(−qt)·N(d1) − K·e^(−rt)·N(d2)
Put  = K·e^(−rt)·N(−d2) − S·e^(−qt)·N(−d1)
```

Greeks are the analytical partial derivatives — delta `∂V/∂S`, gamma `∂²V/∂S²`, vega `∂V/∂σ`, theta `+∂V/∂t` (sign pinned below), rho `∂V/∂r` — all sharing the same `d1, d2, N(d1), φ(d1)` computed **once** per option.

### The structure

One pure kernel function `price_all(S, K, t, σ, r, q, type)` computes `d1/d2` once and fills `PricingResult { price, delta, gamma, vega, theta, rho }`. Individual functions are thin wrappers. The kernel knows **nothing** about Python, contract multipliers, cash, or positions — prices are strictly per share.

### Unit conventions (decided)

- **Theta: `+∂V/∂t` where `t` = time-to-expiry, per year — and it is *positive* for a vanilla** (more time → more value). This is the **opposite sign** of trader-quoted theta, which is decay per *calendar* time: `trader_theta = −∂V/∂t`. The per-day helper returns the screen convention: `theta_per_day = −∂V/∂t / 252` (negative). Pinning this sign now prevents sign errors in Phase 2 P&L attribution.
- **Vega: per unit vol** (σ as a decimal, so vega is literally `∂V/∂σ`; a 1.00 move = 100 vol points).
- Explicit `theta_per_day` and `vega_per_point` helper conversions live at the boundary; the core never bakes them in.
- `N(·)` is computed via `std::erf` (standard library); `φ(·)` is the standard-normal pdf in closed form. No external special-function dependency.
- The finite-difference test asserts the **sign** of each Greek (not just magnitude), so a theta sign-flip fails CI.

### IV inversion

Newton–Raphson using vega (fast where vega is healthy), with a **hand-rolled bisection fallback** for robustness near deep ITM/OTM where vega → 0. Bisection — not Brent — is deliberate: it's ~10 lines, zero-dependency, and guaranteed to converge given price's strict monotonicity in σ (so there's no subtle routine to reinvent). Boost.Math's Brent/TOMS748 can replace it later only if measured speed warrants the dependency. If the input price is outside no-arbitrage bounds, return **`std::optional` / NaN with a status flag** — never a fabricated vol.

### Degenerate inputs, handled explicitly

- `t = 0`: price = intrinsic payoff. Greeks follow the **one-sided limit where it exists** — gamma/theta/vega = 0 in the flat regions away from the strike, delta = 0 or 1. **Exactly at the ATM kink (S = K, t = 0)** delta/gamma/theta are genuinely undefined → return **NaN with a status flag** (same policy as IV-out-of-bounds), *not* an arbitrary 0, so a caller can't mistake a singularity for a real value. Returning 0 is reserved for where the limit genuinely is 0.
- `σ = 0`: deterministic discounted-forward intrinsic.
- Invalid inputs (negative `S`, `K`, `t`): rejected, not silently propagated as NaN.

### Interface (scalar + batch + struct)

Three entry points from Python:
1. Scalar calls for one option.
2. A vectorized path taking NumPy arrays, looping in C++. This is an **interface-contract decision** (CLAUDE.md wants batched NumPy I/O, not per-event Python callbacks), *not* a performance optimization. It releases the GIL as a safe default, but **no speedup is claimed** — throughput is measured in Phase 6, not asserted here.
3. `PricingResult` surfaced as a small Python object.

### How we prove it

Property tests over random inputs:
- Put–call parity: `C − P = Se^(−qt) − Ke^(−rt)`
- No-arbitrage bounds and monotonicity in σ
- IV round-trips
- **Central finite-difference Greeks vs analytical formulas** (the real cross-check)
- Independent reference: cross-check C++ against **SciPy** (a separately-authored implementation) rather than hand-typed "known" numbers.

GoogleTest on the C++ side; pytest across the binding.

### End-to-end build/import gate

Distinct from the unit tests — a green GoogleTest suite can sit on top of broken pybind11/scikit-build wiring, so "build succeeds" is its own gate (and is a named CLAUDE.md Phase 1 exit criterion):

- Clean-environment `pip install -e .` compiles the extension and succeeds.
- `python -c "import backtester; backtester.price_all(...)"` returns a populated `PricingResult`, importing the **compiled** `bsm_cpp` module — not a pure-Python shim.
- The demo notebook executes top-to-bottom via `jupyter nbconvert --execute` (or `nbmake` under pytest) so it can't silently rot.

---

## Why it's built this way

- **Pricing-only first:** everything downstream consumes these numbers. Wrong delta → every hedge wrong; wrong theta units → every P&L attribution wrong. Isolating the kernel means later bugs can't hide here. It's also the Phase 1 review gate.
- **Multiplier/accounting stay out of the kernel:** the "multiply contract size twice" bug happens when pricing and accounting blur. A pure per-share kernel makes it structurally impossible.
- **Generalized BSM with `r, q` now** (first experiment zeroes them): strict superset, makes put–call parity the natural test, generalizes to cost-of-carry later with no rewrite.
- **Shared intermediates:** correctness and consistency first (all Greeks from the same `d1`), speed second — not premature optimization.
- **Finite-difference + SciPy cross-checks:** independent confirmations. Analytical Greeks can be self-consistently wrong; a numerical derivative and a second implementation catch that.
- **Serves the learning goal:** the decisions that matter (unit conventions, interface contracts, failure behavior) are surfaced as explicit choices, and validation is designed so the results can be personally defended.

---

## Limitation to keep honest

Phase 1 proves the pricing is *mathematically* correct. It says **nothing** yet about whether the *modeling assumptions* (constant vol, GBM, European, frictionless) are reasonable — that is Phase 2+ territory. "Tests pass" must not be read as "the research is sound."

---

## Exit criteria

Build/import succeeds, tests pass, unit conventions are documented, and each pricing input's effect on output can be explained. Do not implement the simulator until this foundation is reviewed.

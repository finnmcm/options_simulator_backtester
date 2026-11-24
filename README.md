# Options Backtester

Hybrid C++/Python options pricing and backtesting research platform. See
`CLAUDE.md` for the full project spec and `PHASE_1.md` for the current phase.

**Phase 1 (current): pricing kernel.** A pure C++20 Black–Scholes–Merton
pricing/Greeks/IV kernel, exposed to Python via pybind11, validated against
put–call parity, finite-difference Greeks, no-arbitrage bounds, and an
independent SciPy reference. No market simulation, portfolio, or execution yet.

## Layout

```
cpp/include/bsm/   BSM kernel headers (pricing.hpp, iv.hpp)
cpp/src/           implementations
cpp/tests/         GoogleTest suite (parity, finite-diff Greeks, IV, edge cases)
cpp/bindings/      pybind11 module (_bsm)
python/backtester/ Python package + NumPy-broadcasting wrappers + pytest suite
notebooks/         01_pricing_and_greeks.ipynb
```

## Conventions

- Prices are **per share** — no contract multiplier in the pricing layer.
- `theta` is `+dV/dt` (time-to-expiry), **per year, positive** for a vanilla.
  `theta_per_day()` returns the trader/screen convention (negative).
- `vega` is per unit vol; `vega_per_point()` gives per-1%-move.
- Degenerate inputs are explicit: at expiry, Greeks are the one-sided limit and
  **NaN at the ATM kink** (`S == K`); IV inversion returns `None`/`NaN` when the
  price is outside no-arbitrage bounds — never a fabricated value.

## Build & test

C++ kernel + GoogleTest (standalone):

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Python extension (editable install) + pytest:

```bash
pip install -e '.[test]'          # builds the C++ extension via scikit-build-core
pytest python/backtester/tests    # cross-checks vs SciPy, array/scalar consistency
```

Notebook (executes top-to-bottom):

```bash
jupyter nbconvert --to notebook --execute notebooks/01_pricing_and_greeks.ipynb
```

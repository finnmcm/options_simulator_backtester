"""Vectorized NumPy/SciPy Black-Scholes reference — the comparison baseline.

This exists to answer "was the C++ kernel worth it?" It is the idiomatic way a
quant would price a grid in the NumPy ecosystem (SciPy's ``norm`` for the CDF),
so benchmarking the C++ ``price_all_array`` against it is an apples-to-apples
speed comparison. A test asserts this agrees with the kernel to ~1e-9, so it is
also an independent correctness cross-check — a slow-but-right oracle.

Requires SciPy (already a dev/test dependency). The main package never imports
this module, so SciPy is not a runtime dependency of the backtester itself.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .. import OptionType


def bsm_numpy(S, K, t, sigma, r, q, option_type=OptionType.Call) -> dict:
    """Vectorized BSM price/delta/gamma. Returns a dict of broadcast arrays,
    matching the shape of ``backtester.price_all_array``'s output subset used by
    the engine."""
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    sqrt_t = np.sqrt(t)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    dfq = np.exp(-q * t)
    dfr = np.exp(-r * t)
    pdf = norm.pdf(d1)

    gamma = dfq * pdf / (S * sigma * sqrt_t)
    if option_type == OptionType.Call:
        price = S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
        delta = dfq * norm.cdf(d1)
    else:
        price = K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)
        delta = -dfq * norm.cdf(-d1)

    return {"price": price, "delta": delta, "gamma": gamma}

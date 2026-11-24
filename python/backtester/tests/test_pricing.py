"""Cross-language checks: the compiled kernel vs an independent SciPy reference,
plus build/import sanity and scalar/array consistency."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

import backtester as bt
from backtester import OptionType


# --- Independent SciPy reference implementation (separately authored) -------
def ref_price(S, K, t, sigma, r, q, call):
    if t == 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    dfq, dfr = math.exp(-q * t), math.exp(-r * t)
    if call:
        return S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
    return K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)


def ref_greeks(S, K, t, sigma, r, q, call):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    dfq, dfr = math.exp(-q * t), math.exp(-r * t)
    pdf = norm.pdf(d1)
    gamma = dfq * pdf / (S * sigma * math.sqrt(t))
    vega = S * dfq * pdf * math.sqrt(t)
    if call:
        delta = dfq * norm.cdf(d1)
        rho = K * t * dfr * norm.cdf(d2)
        theta_cal = (-S * dfq * pdf * sigma / (2 * math.sqrt(t))
                     - r * K * dfr * norm.cdf(d2) + q * S * dfq * norm.cdf(d1))
    else:
        delta = -dfq * norm.cdf(-d1)
        rho = -K * t * dfr * norm.cdf(-d2)
        theta_cal = (-S * dfq * pdf * sigma / (2 * math.sqrt(t))
                     + r * K * dfr * norm.cdf(-d2) - q * S * dfq * norm.cdf(-d1))
    # Our convention is +dV/dt = -theta_calendar.
    return dict(delta=delta, gamma=gamma, vega=vega, theta=-theta_cal, rho=rho)


CASES = [
    (100, 100, 0.5, 0.20, 0.00, 0.00),
    (100, 90, 1.0, 0.25, 0.03, 0.01),
    (100, 120, 0.25, 0.35, 0.05, 0.02),
    (50, 55, 0.75, 0.40, -0.01, 0.00),
]


def test_import_and_pricing_result():
    """Build/import gate: the compiled module imports and returns a result."""
    r = bt.price_all(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType.Call)
    assert isinstance(r, bt.PricingResult)
    assert r.price > 0
    assert "_bsm" in type(r).__module__ or hasattr(bt, "_bsm")


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("S,K,t,sigma,r,q", CASES)
def test_price_matches_scipy(S, K, t, sigma, r, q, call):
    ot = OptionType.Call if call else OptionType.Put
    got = bt.price(S, K, t, sigma, r, q, ot)
    assert got == pytest.approx(ref_price(S, K, t, sigma, r, q, call), abs=1e-10)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("S,K,t,sigma,r,q", CASES)
def test_greeks_match_scipy(S, K, t, sigma, r, q, call):
    ot = OptionType.Call if call else OptionType.Put
    res = bt.price_all(S, K, t, sigma, r, q, ot)
    ref = ref_greeks(S, K, t, sigma, r, q, call)
    for name, expected in ref.items():
        assert getattr(res, name) == pytest.approx(expected, abs=1e-9), name


def test_array_matches_scalar():
    S = np.array([90.0, 100.0, 110.0])
    out = bt.price_all_array(S, 100.0, 0.5, 0.2, 0.01, 0.0, OptionType.Call)
    for i, s in enumerate(S):
        scalar = bt.price_all(s, 100.0, 0.5, 0.2, 0.01, 0.0, OptionType.Call)
        assert out["price"][i] == pytest.approx(scalar.price)
        assert out["delta"][i] == pytest.approx(scalar.delta)


def test_array_broadcasting_shape():
    S = np.linspace(80, 120, 5).reshape(5, 1)
    sigma = np.linspace(0.1, 0.4, 3).reshape(1, 3)
    delta = bt.delta_array(S, 100.0, 0.5, sigma, 0.0, 0.0, OptionType.Call)
    assert delta.shape == (5, 3)


def test_theta_sign_and_per_day_helper():
    res = bt.price_all(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType.Call)
    assert res.theta > 0  # +dV/dt is positive
    assert bt.theta_per_day(res.theta) < 0  # screen convention is negative
    assert bt.theta_per_day(res.theta) == pytest.approx(-res.theta / 252.0)

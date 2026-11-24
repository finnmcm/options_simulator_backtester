"""Implied-vol inversion through the Python surface."""

from __future__ import annotations

import numpy as np
import pytest

import backtester as bt
from backtester import OptionType


@pytest.mark.parametrize("call", [True, False])
def test_scalar_round_trip(call):
    ot = OptionType.Call if call else OptionType.Put
    sigma = 0.27
    p = bt.price(100, 105, 0.75, sigma, 0.02, 0.01, ot)
    iv = bt.implied_volatility(p, 100, 105, 0.75, 0.02, 0.01, ot)
    assert iv == pytest.approx(sigma, abs=1e-6)


def test_unattainable_price_returns_none():
    # Call worth more than the underlying is impossible.
    iv = bt.implied_volatility(101.0, 100, 100, 0.5, 0.0, 0.0, OptionType.Call)
    assert iv is None


def test_array_round_trip_and_nan():
    sig = np.array([0.1, 0.2, 0.4])
    prices = bt.price_array(100.0, 100.0, 0.5, sig, 0.0, 0.0, OptionType.Call)
    iv = bt.implied_volatility_array(prices, 100.0, 100.0, 0.5, 0.0, 0.0,
                                     OptionType.Call)
    np.testing.assert_allclose(iv, sig, atol=1e-6)

    # An unattainable entry comes back as NaN, not a fabricated vol.
    bad = bt.implied_volatility_array([200.0], 100.0, 100.0, 0.5, 0.0, 0.0,
                                      OptionType.Call)
    assert np.isnan(bad[0])

"""Options backtester — Python research layer (Phase 1: pricing kernel).

The compiled C++ core lives in ``backtester._bsm``. Scalar entry points are
re-exported directly; the ``*_array`` helpers add NumPy broadcasting on top of
the C++ batch functions (the C++ side only ever sees contiguous, equal-length
float64 arrays, and releases the GIL for the loop).

Unit conventions (see PHASE_1.md):
  * theta is +dV/dt (time-to-expiry), per year, *positive* for a vanilla.
    Use ``theta_per_day`` for the trader/screen convention (negative).
  * vega is per unit vol; use ``vega_per_point`` for per-1%-move.
Prices are per share — no contract multiplier lives in this layer.
"""

from __future__ import annotations

import numpy as np

from . import _bsm
from ._bsm import (
    OptionType,
    PricingResult,
    implied_volatility,
    price,
    price_all,
    theta_per_day,
    vega_per_point,
)

__all__ = [
    "OptionType",
    "PricingResult",
    "price",
    "price_all",
    "implied_volatility",
    "theta_per_day",
    "vega_per_point",
    "price_all_array",
    "price_array",
    "delta_array",
    "gamma_array",
    "vega_array",
    "theta_array",
    "rho_array",
    "implied_volatility_array",
]

_GREEK_FIELDS = ("price", "delta", "gamma", "vega", "theta", "rho")


def _broadcast(*arrays):
    """Broadcast inputs to a common shape, returning (shape, flat_contiguous)."""
    bc = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in arrays])
    shape = bc[0].shape
    flat = [np.ascontiguousarray(a).ravel() for a in bc]
    return shape, flat


def price_all_array(S, K, t, sigma, r, q, option_type):
    """Vectorized price + Greeks. Returns a dict of broadcast-shaped arrays."""
    shape, (S, K, t, sigma, r, q) = _broadcast(S, K, t, sigma, r, q)
    cols = _bsm.price_all_batch(S, K, t, sigma, r, q, option_type)
    return {name: col.reshape(shape) for name, col in zip(_GREEK_FIELDS, cols)}


def _field_array(field):
    def fn(S, K, t, sigma, r, q, option_type):
        return price_all_array(S, K, t, sigma, r, q, option_type)[field]

    fn.__name__ = f"{field}_array"
    fn.__doc__ = f"Vectorized {field} (broadcast over inputs)."
    return fn


price_array = _field_array("price")
delta_array = _field_array("delta")
gamma_array = _field_array("gamma")
vega_array = _field_array("vega")
theta_array = _field_array("theta")
rho_array = _field_array("rho")


def implied_volatility_array(price, S, K, t, r, q, option_type, tol=1e-8,
                             max_iter=100):
    """Vectorized implied vol. NaN where the price is unattainable."""
    shape, (price, S, K, t, r, q) = _broadcast(price, S, K, t, r, q)
    iv = _bsm.implied_volatility_batch(price, S, K, t, r, q, option_type, tol,
                                       max_iter)
    return iv.reshape(shape)

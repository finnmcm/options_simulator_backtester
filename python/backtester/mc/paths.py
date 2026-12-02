"""Geometric Brownian motion path generation for the Monte Carlo backtester.

One seed initializes one NumPy ``Generator`` (PCG64), which produces a single
stream of standard-normal draws shaped ``(n_paths, n_steps)``. Different paths
consume different slices of that one stream — we do **not** reseed per path
(nearby seeds can yield correlated streams; one stream sliced into chunks is
the clean way to get independent paths), so the whole batch reproduces from the
single ``seed``.

The paths are the **exact** GBM solution in log form, so there is no
time-discretization error — each step is an exact lognormal increment, not an
Euler approximation:

    S_{n+1} = S_n * exp( (mu - 0.5*sigma**2)*dt + sigma*sqrt(dt)*Z ),   Z ~ N(0,1)

Conventions (see PHASE_2.md):
  * ``sigma`` is the PROCESS volatility (annualized, decimal) — the true
    jumpiness of the simulated underlying, distinct from market implied vol. A
    single path's *realized* vol is a random outcome that scatters around it.
  * ``dt`` is in years; the first experiment uses ``1/252`` (one trading day).
  * The returned array has shape ``(n_paths, n_steps + 1)``: column 0 is ``s0``
    for every path, columns ``1..n_steps`` are the simulated closes. The ``+1``
    is the shared starting price (day 0), so a row is a full day-0..day-D
    history.
"""

from __future__ import annotations

import numpy as np


def generate_gbm_paths(s0, mu, sigma, dt, n_steps, n_paths, seed):
    """Simulate GBM price paths. Returns an ``(n_paths, n_steps + 1)`` array.

    Parameters
    ----------
    s0 : float      Starting underlying price (> 0), shared by every path.
    mu : float      Annualized drift. The first experiment uses 0.
    sigma : float   Annualized PROCESS volatility (>= 0, decimal).
    dt : float      Time step in years (> 0), e.g. 1/252 for one trading day.
    n_steps : int   Number of steps to advance (>= 1), e.g. 30 trading days.
    n_paths : int   Number of independent paths to simulate (>= 1).
    seed : int or None
        Seed for the single ``default_rng`` stream. Pass an int for a
        reproducible batch; ``None`` draws a nondeterministic seed from the OS.
    """
    if not s0 > 0:
        raise ValueError(f"s0 must be > 0, got {s0}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps)) # z is a matrix of standard normal draws, shape (n_paths, n_steps)

    drift = (mu - 0.5 * sigma**2) * dt         # scalar log-drift per step - deterministic part
    diffusion = sigma * np.sqrt(dt)            # scalar log-vol per step - stochastic part
    log_increments = drift + diffusion * z     # (n_paths, n_steps)

    # Cumulative log-return along each path, then exponentiate off s0. Prepending
    # a zero column makes day 0 exactly s0 (not an approximation of it).
    cum_log = np.cumsum(log_increments, axis=1) # Cumulative sum of log increments along each path, shape (n_paths, n_steps) - 
    # describes the price on each day for all paths
    paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(cum_log)
    return paths


def realized_volatility(paths, dt):
    """Per-path annualized realized volatility (a diagnostic, never an input).

    This is the actual, after-the-fact jumpiness each path happened to produce.
    It scatters around the process ``sigma`` used to generate the paths and must
    never be fed back into pricing. Returns a ``(n_paths,)`` array: the sample
    standard deviation (``ddof=1``) of each path's log-returns, annualized by
    ``1/sqrt(dt)``.
    """
    log_returns = np.diff(np.log(paths), axis=1)
    return log_returns.std(axis=1, ddof=1) / np.sqrt(dt)

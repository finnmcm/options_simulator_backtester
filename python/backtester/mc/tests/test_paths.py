"""GBM generator checks (PHASE_2.md Exit criterion 2).

Statistical assertions use bands derived from the sample itself (k standard
errors), not hand-tuned magic numbers, so they are robust rather than fragile:
  * mean per-step log-return  ~ (mu - 0.5*sigma**2)*dt
  * variance of log-returns   ~ sigma**2 * dt
Plus exact checks: shape, the shared day-0 column, reproducibility from the
seed, the sigma=0 degenerate case, and input validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester.mc import generate_gbm_paths, realized_volatility

DT = 1.0 / 252.0


def test_shape_and_initial_column():
    paths = generate_gbm_paths(100.0, 0.0, 0.20, DT, 30, 50, seed=1)
    assert paths.shape == (50, 31)          # (n_paths, n_steps + 1)
    assert np.all(paths[:, 0] == 100.0)     # day 0 is exactly s0, every path
    assert np.all(paths > 0)                # GBM stays strictly positive


def test_reproducible_from_seed():
    a = generate_gbm_paths(100.0, 0.0, 0.20, DT, 30, 100, seed=7)
    b = generate_gbm_paths(100.0, 0.0, 0.20, DT, 30, 100, seed=7)
    assert np.array_equal(a, b)             # bit-identical, same seed


def test_different_seed_differs():
    a = generate_gbm_paths(100.0, 0.0, 0.20, DT, 30, 100, seed=7)
    b = generate_gbm_paths(100.0, 0.0, 0.20, DT, 30, 100, seed=8)
    assert not np.array_equal(a, b)


def test_log_return_moments_match_inputs():
    """Mean and variance of per-step log-returns match the exact-GBM targets
    within a few standard errors computed from the sample."""
    mu, sigma = 0.05, 0.30
    n_steps, n_paths = 30, 20_000
    paths = generate_gbm_paths(100.0, mu, sigma, DT, n_steps, n_paths, seed=12345)

    log_ret = np.diff(np.log(paths), axis=1).ravel()
    m = log_ret.size

    target_mean = (mu - 0.5 * sigma**2) * DT
    target_var = sigma**2 * DT

    # SE of the sample mean; SE of the sample variance for ~normal data.
    se_mean = log_ret.std(ddof=1) / np.sqrt(m)
    se_var = target_var * np.sqrt(2.0 / m)

    assert abs(log_ret.mean() - target_mean) < 4.0 * se_mean
    assert abs(log_ret.var(ddof=1) - target_var) < 5.0 * se_var


def test_zero_vol_is_deterministic_drift():
    """sigma=0: randomness vanishes and every path is the pure drift curve
    s0*exp(mu*t), identical across paths."""
    mu = 0.10
    paths = generate_gbm_paths(100.0, mu, 0.0, DT, 30, 10, seed=3)
    t = np.arange(31) * DT
    expected = 100.0 * np.exp(mu * t)
    assert np.allclose(paths, expected)     # broadcasts: all 10 paths equal


def test_realized_vol_centers_on_process_vol():
    """Per-path realized vol scatters around the process sigma; its average
    across many paths is close to it."""
    sigma = 0.30
    paths = generate_gbm_paths(100.0, 0.0, sigma, DT, 252, 5_000, seed=99)
    rv = realized_volatility(paths, DT)
    assert rv.shape == (5_000,)
    assert abs(rv.mean() - sigma) < 0.01    # centered on the input
    assert rv.std() > 0.0                   # individual paths genuinely scatter


@pytest.mark.parametrize(
    "s0,sigma,dt,n_steps,n_paths",
    [
        (0.0, 0.2, DT, 30, 10),             # s0 not > 0
        (-1.0, 0.2, DT, 30, 10),
        (100.0, -0.1, DT, 30, 10),          # sigma < 0
        (100.0, 0.2, 0.0, 30, 10),          # dt not > 0
        (100.0, 0.2, DT, 0, 10),            # n_steps < 1
        (100.0, 0.2, DT, 30, 0),            # n_paths < 1
    ],
)
def test_invalid_inputs_raise(s0, sigma, dt, n_steps, n_paths):
    with pytest.raises(ValueError):
        generate_gbm_paths(s0, 0.0, sigma, dt, n_steps, n_paths, seed=0)

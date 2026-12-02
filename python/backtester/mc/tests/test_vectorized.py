"""Vectorized engine vs the single-path oracle.

``run_single_path`` is the hand-checked reference (its P&L reconciles via an
independent route). The fast ``run_paths`` must reproduce it path-for-path; that
equality is what lets us trust the vectorized numbers. We also check the batch
turnover/cost match and the input guard.
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester import OptionType
from backtester.mc import generate_gbm_paths, run_paths, run_single_path

DT = 1.0 / 252.0
K = 100.0


@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
@pytest.mark.parametrize("market_iv,process_vol", [(0.20, 0.30), (0.20, 0.20), (0.30, 0.20)])
@pytest.mark.parametrize("cost_per_share", [0.0, 0.015])
def test_matches_single_path_oracle(option_type, market_iv, process_vol, cost_per_share):
    paths = generate_gbm_paths(100.0, 0.0, process_vol, DT, 30, 200, seed=2024)
    batch = run_paths(
        paths, K, market_iv, DT, option_type=option_type, cost_per_share=cost_per_share
    )

    # Reference: run each path through the single-path engine.
    ref_pnl = np.empty(paths.shape[0])
    ref_turn = np.empty(paths.shape[0])
    ref_cost = np.empty(paths.shape[0])
    for i, path in enumerate(paths):
        res = run_single_path(
            path, K, market_iv, DT,
            option_type=option_type, cost_per_share=cost_per_share,
        )
        ref_pnl[i] = res.pnl
        ref_turn[i] = res.turnover
        ref_cost[i] = res.total_cost

    np.testing.assert_allclose(batch.pnl, ref_pnl, atol=1e-7, rtol=0)
    np.testing.assert_allclose(batch.turnover, ref_turn, atol=1e-7, rtol=0)
    np.testing.assert_allclose(batch.total_cost, ref_cost, atol=1e-9, rtol=0)


def test_result_shapes_and_realized_vol():
    paths = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 500, seed=7)
    res = run_paths(paths, K, 0.20, DT)
    for arr in (res.pnl, res.turnover, res.total_cost, res.realized_vol):
        assert arr.shape == (500,)
    assert np.all(res.total_cost == 0.0)        # no cost by default
    assert abs(res.realized_vol.mean() - 0.30) < 0.02  # centers on process vol


def test_rejects_1d_input():
    path = generate_gbm_paths(100.0, 0.0, 0.30, DT, 30, 1, seed=1)[0]  # 1-D
    with pytest.raises(ValueError):
        run_paths(path, K, 0.20, DT)

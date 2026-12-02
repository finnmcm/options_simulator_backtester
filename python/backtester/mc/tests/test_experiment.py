"""Config / Results / comparison runner checks.

Covers: reproducibility from the seed, summary stats vs direct NumPy, the
analytical expected-P&L cross-check (sim mean vs local gamma theory), common
random numbers (shared seed + process vol => identical paths), paired-difference
correctness, and the run_comparison guards.
"""

from __future__ import annotations

import numpy as np
import pytest

from backtester.mc import (
    Comparison,
    Config,
    format_comparison,
    format_summary,
    run_comparison,
    run_experiment,
)

MAIN = Config(market_iv=0.20, process_vol=0.30)
MATCHED = Config(market_iv=0.20, process_vol=0.20)
REVERSED = Config(market_iv=0.30, process_vol=0.20)


def test_reproducible_from_seed():
    a = run_experiment(Config(n_paths=500, seed=99))
    b = run_experiment(Config(n_paths=500, seed=99))
    assert np.array_equal(a.pnl, b.pnl)
    assert np.array_equal(a.paths, b.paths)


def test_summary_stats_match_numpy():
    r = run_experiment(Config(n_paths=3000, seed=7))
    p = r.pnl
    assert r.n == 3000
    assert r.mean == pytest.approx(p.mean())
    assert r.std == pytest.approx(p.std(ddof=1))
    assert r.se == pytest.approx(p.std(ddof=1) / np.sqrt(p.size))
    assert r.loss_prob == pytest.approx((p < 0).mean())
    assert r.quantiles() == pytest.approx(np.quantile(p, (0.05, 0.50, 0.95)))
    lo, hi = r.ci95
    assert lo == pytest.approx(r.mean - 1.959963984540054 * r.se)
    assert hi == pytest.approx(r.mean + 1.959963984540054 * r.se)


@pytest.mark.parametrize("cfg", [MAIN, REVERSED])
def test_theory_crosscheck_agrees(cfg):
    """Simulated mean and the local gamma expected-P&L agree to a few percent
    (the gap is the discrete-hedging residual, not noise)."""
    r = run_experiment(cfg)
    assert np.sign(r.predicted_mean) == np.sign(r.mean)
    assert abs(r.predicted_mean - r.mean) < 0.05 * abs(r.mean)


def test_matched_theory_is_zero_and_sim_brackets_zero():
    r = run_experiment(MATCHED)
    assert r.predicted_mean == 0.0            # vol gap is exactly 0
    lo, hi = r.ci95
    assert lo < 0.0 < hi                      # sim mean statistically consistent with 0


def test_common_random_numbers_same_process_vol_identical_paths():
    """Matched and reversed share seed AND process vol (0.20), so their price
    paths are byte-identical — only the pricing/hedge IV differs."""
    cmp = run_comparison([MATCHED, REVERSED])
    assert np.array_equal(cmp.cases[0].paths, cmp.cases[1].paths)
    # Main uses process vol 0.30 -> different paths from the same shocks.
    main = run_experiment(MAIN)
    assert not np.array_equal(main.paths, cmp.cases[0].paths)


def test_paired_diff_identity_and_se():
    cmp = run_comparison([MAIN, MATCHED, REVERSED])
    mean, se = cmp.paired_diff(0, 1)
    a, b = cmp.cases[0].pnl, cmp.cases[1].pnl
    # Paired mean difference equals the difference of means (linearity)...
    assert mean == pytest.approx(cmp.cases[0].mean - cmp.cases[1].mean)
    # ...but the paired SE is smaller than the naive independent-difference SE
    # because common random numbers cancel shared noise.
    indep_se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    assert se < indep_se
    assert se == pytest.approx((a - b).std(ddof=1) / np.sqrt(a.size))


def test_run_comparison_rejects_mismatched_crn():
    with pytest.raises(ValueError):
        run_comparison([Config(seed=1), Config(seed=2)])          # seeds differ
    with pytest.raises(ValueError):
        run_comparison([Config(n_paths=100), Config(n_paths=200)])  # N differs


def test_formatters_smoke():
    cmp = run_comparison([MAIN, MATCHED, REVERSED])
    s = format_summary(cmp.cases[0])
    assert "mean P&L" in s and "theory E[P&L]" in s and MAIN.label in s
    full = format_comparison(cmp)
    assert "Paired differences" in full
    assert full.count("Case ") == 3

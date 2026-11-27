"""Tests for Ledoit-Wolf portfolio optimizer and walk-forward backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.backtest.walk_forward import compute_accuracy_progression, run_walk_forward_backtest
from app.portfolio.optimizer import optimize_portfolio
from tests.conftest import make_synthetic_ohlcv


def test_ledoit_wolf_portfolio_optimizer_constraints() -> None:
    rng = np.random.default_rng(99)
    returns_df = pd.DataFrame(
        {
            "AAA": rng.normal(0.001, 0.015, 120),
            "BBB": rng.normal(0.0005, 0.012, 120),
            "CCC": rng.normal(-0.0002, 0.020, 120),
        }
    )
    res = optimize_portfolio(
        symbols=["AAA", "BBB", "CCC"],
        expected_returns=np.array([0.002, 0.001, -0.0005]),
        returns_df=returns_df,
        risk_aversion=2.5,
        max_weight=0.5,
    )
    weights = list(res["weights"].values())
    assert all(0.0 <= w <= 0.500001 for w in weights)
    assert res["total_allocation"] <= 1.000001
    assert 0.0 <= res["shrinkage_alpha"] <= 1.0
    assert res["cvar_95"] >= res["var_95"]

    # Turnover penalty should reduce turnover relative to zero-penalty rebalance from prev_weights
    prev = {"AAA": 0.1, "BBB": 0.4, "CCC": 0.4}
    res_no_pen = optimize_portfolio(
        ["AAA", "BBB", "CCC"], np.array([0.002, 0.001, -0.0005]), returns_df, max_weight=0.5, prev_weights=prev
    )
    res_pen = optimize_portfolio(
        ["AAA", "BBB", "CCC"],
        np.array([0.002, 0.001, -0.0005]),
        returns_df,
        max_weight=0.5,
        prev_weights=prev,
        turnover_penalty=0.5,
    )
    assert res_pen["turnover"] <= res_no_pen["turnover"] + 1e-6

    # Unified GARCH+Bayes+LW mode scales covariance with forward_variances
    res_uni = optimize_portfolio(
        ["AAA", "BBB", "CCC"],
        np.array([0.002, 0.001, -0.0005]),
        returns_df,
        max_weight=0.5,
        forward_variances=np.array([0.0004, 0.0009, 0.0016]),
    )
    assert res_uni["covariance_mode"] == "unified_garch_bayes_lw"
    assert res_uni["expected_variance"] > res["expected_variance"]


def test_walk_forward_backtest_metrics() -> None:
    df = make_synthetic_ohlcv(n=240, seed=55)
    bt = run_walk_forward_backtest(df, horizon=1, train_window=120, step_size=5, cost_bps=15.0)
    assert bt["n_steps"] > 5
    assert 0.0 <= bt["directional_accuracy"] <= 1.0
    assert bt["max_drawdown"] <= 0.0
    assert -1.0 <= bt["rank_ic"] <= 1.0

    prog = compute_accuracy_progression(df, horizon=1, step_size=5)
    assert len(prog["progression"]) >= 3
    assert prog["n_eval_steps"] > 10

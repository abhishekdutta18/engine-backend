"""Causal walk-forward backtester with transaction costs, RankIC, and drawdown metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.data.features import build_stationary_features
from app.models.bayesian_model import BayesianReturnModel


def run_walk_forward_backtest(
    df_ohlcv: pd.DataFrame,
    horizon: int = 1,
    train_window: int = 120,
    step_size: int = 5,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    """Run strictly causal walk-forward validation on OHLCV data."""
    feat_df = build_stationary_features(df_ohlcv, horizon=horizon)
    valid_df = feat_df.dropna(subset=["target_return"]).reset_index(drop=True)
    if len(valid_df) < train_window + horizon + 10:
        raise ValueError(
            f"Insufficient history for walk-forward backtest ({len(valid_df)} < {train_window + horizon + 10})"
        )

    preds: list[float] = []
    actuals: list[float] = []
    net_returns: list[float] = []
    eval_dates: list[str] = []
    prev_pos = 0.0
    cost_rate = cost_bps / 10000.0

    for idx in range(train_window + horizon, len(valid_df), max(step_size, horizon)):
        # Exclude the last `horizon` training rows whose forward target overlaps `idx`
        train_end = idx - horizon
        train_start = max(0, train_end - train_window)
        train_slice = valid_df.iloc[train_start:train_end]
        if len(train_slice) < 30:
            continue

        model = BayesianReturnModel()
        model.fit(train_slice)
        pred = model.predict_row(valid_df.iloc[idx])
        actual = float(valid_df.iloc[idx]["target_return"])

        # Cost-aware & uncertainty-scaled position sizing with hysteresis
        edge = pred.mean - prev_pos * 0.0 - (1.0 - prev_pos) * cost_rate
        if pred.mean > cost_rate:
            # Smoothly scale exposure by signal-to-noise ratio
            snr = pred.mean / max(float(np.sqrt(pred.variance)), 1e-6)
            pos = float(np.clip(snr, 0.25, 1.0))
        elif pred.mean <= 0.0:
            pos = 0.0
        else:
            # Hold existing position if positive but below entry cost threshold
            pos = prev_pos

        turnover = abs(pos - prev_pos)
        net_ret = pos * actual - turnover * cost_rate
        prev_pos = pos

        preds.append(pred.mean)
        actuals.append(actual)
        net_returns.append(net_ret)
        eval_dates.append(str(valid_df.iloc[idx]["ts"]))

    if not preds:
        raise ValueError("Walk-forward loop produced zero evaluation steps")

    preds_arr = np.asarray(preds, dtype=float)
    acts_arr = np.asarray(actuals, dtype=float)
    nets_arr = np.asarray(net_returns, dtype=float)

    corr, pval = spearmanr(preds_arr, acts_arr)
    rank_ic = float(corr) if np.isfinite(corr) else 0.0
    rank_ic_p = float(pval) if np.isfinite(pval) else 1.0

    dir_acc = float(np.mean((preds_arr > 0) == (acts_arr > 0)))
    rmse = float(np.sqrt(np.mean((preds_arr - acts_arr) ** 2)))

    equity = np.exp(np.cumsum(nets_arr))
    cum_ret = float(equity[-1] - 1.0)
    running_max = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    dd_series = equity / running_max - 1.0
    max_dd = float(np.min(dd_series))

    periods_per_year = 252.0 / max(step_size, horizon)
    std_net = float(np.std(nets_arr, ddof=1)) if len(nets_arr) > 1 else 0.0
    ann_sharpe = float((np.mean(nets_arr) / std_net) * np.sqrt(periods_per_year)) if std_net > 1e-12 else 0.0

    bench_equity = np.exp(np.cumsum(acts_arr))
    bench_cum = float(bench_equity[-1] - 1.0)
    bench_std = float(np.std(acts_arr, ddof=1)) if len(acts_arr) > 1 else 0.0
    bench_sharpe = float((np.mean(acts_arr) / bench_std) * np.sqrt(periods_per_year)) if bench_std > 1e-12 else 0.0

    equity_curve = [
        {"ts": ts, "equity": float(eq), "drawdown": float(dd)}
        for ts, eq, dd in zip(eval_dates, equity, dd_series)
    ]

    return {
        "n_steps": int(len(preds)),
        "horizon": int(horizon),
        "rank_ic": rank_ic,
        "rank_ic_pvalue": rank_ic_p,
        "directional_accuracy": dir_acc,
        "rmse": rmse,
        "cumulative_return": cum_ret,
        "annualized_sharpe": ann_sharpe,
        "benchmark_return": bench_cum,
        "benchmark_sharpe": bench_sharpe,
        "max_drawdown": max_dd,
        "cost_bps": float(cost_bps),
        "equity_curve": equity_curve,
    }


def compute_accuracy_progression(
    df_ohlcv: pd.DataFrame,
    horizon: int = 1,
    step_size: int = 5,
    chunk_points: int = 12,
) -> dict[str, Any]:
    """Measure expanding-window accuracy and RMSE progression on real market data."""
    feat_df = build_stationary_features(df_ohlcv, horizon=horizon)
    valid_df = feat_df.dropna(subset=["target_return"]).reset_index(drop=True)
    if len(valid_df) < 80:
        raise ValueError(f"Insufficient history for performance progression ({len(valid_df)} < 80)")

    min_train = 50
    preds: list[float] = []
    actuals: list[float] = []
    dates: list[str] = []

    for idx in range(min_train + horizon, len(valid_df), max(step_size, horizon)):
        train_slice = valid_df.iloc[: idx - horizon]
        model = BayesianReturnModel()
        model.fit(train_slice)
        pred = model.predict_row(valid_df.iloc[idx])
        preds.append(pred.mean)
        actuals.append(float(valid_df.iloc[idx]["target_return"]))
        dates.append(str(valid_df.iloc[idx]["ts"]))

    if len(preds) < 10:
        raise ValueError("Not enough evaluation steps for progression")

    p_arr = np.asarray(preds, dtype=float)
    a_arr = np.asarray(actuals, dtype=float)
    hits = (p_arr > 0) == (a_arr > 0)
    sq_err = (p_arr - a_arr) ** 2

    # Rolling window (last 20 eval steps) + cumulative expanding accuracy
    win = max(10, len(preds) // max(chunk_points, 4))
    sample_indices = np.linspace(win, len(preds), min(chunk_points, len(preds) - win + 1), dtype=int)
    sample_indices = sorted(set(int(i) for i in sample_indices if i >= win))

    progression = []
    for end_i in sample_indices:
        roll_acc = float(np.mean(hits[end_i - win : end_i]) * 100.0)
        cum_acc = float(np.mean(hits[:end_i]) * 100.0)
        roll_rmse_bps = float(np.sqrt(np.mean(sq_err[end_i - win : end_i])) * 10000.0)
        strat_ret_pct = float((np.exp(np.sum(np.where(p_arr[:end_i] > 0, a_arr[:end_i], 0.0))) - 1.0) * 100.0)
        bench_ret_pct = float((np.exp(np.sum(a_arr[:end_i])) - 1.0) * 100.0)
        progression.append(
            {
                "ts": dates[end_i - 1],
                "rolling_accuracy_pct": round(roll_acc, 2),
                "cumulative_accuracy_pct": round(cum_acc, 2),
                "rolling_rmse_bps": round(roll_rmse_bps, 2),
                "strategy_return_pct": round(strat_ret_pct, 2),
                "benchmark_return_pct": round(bench_ret_pct, 2),
            }
        )

    first_acc = progression[0]["rolling_accuracy_pct"]
    last_acc = progression[-1]["rolling_accuracy_pct"]
    first_rmse = progression[0]["rolling_rmse_bps"]
    last_rmse = progression[-1]["rolling_rmse_bps"]

    return {
        "n_bars": int(len(df_ohlcv)),
        "n_eval_steps": int(len(preds)),
        "initial_accuracy_pct": first_acc,
        "latest_accuracy_pct": last_acc,
        "accuracy_delta_pct": round(last_acc - first_acc, 2),
        "initial_rmse_bps": first_rmse,
        "latest_rmse_bps": last_rmse,
        "rmse_reduction_bps": round(first_rmse - last_rmse, 2),
        "progression": progression,
    }

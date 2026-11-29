"""Causal walk-forward backtester with transaction costs, RankIC, and drawdown metrics.

Timing convention (no same-bar look-ahead): features are known at the close of decision bar t; the
position is entered at the open of bar t+1 and held for `horizon` bars, exiting at the open of bar
t+1+horizon. Decisions are taken every `horizon` bars, so consecutive holding blocks are contiguous and
no bar is skipped. The model is refit every `step_size` bars (`retrain_every`), independently of the
evaluation cadence.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.data.features import build_stationary_features
from app.data.timeframes import bars_per_year
from app.models.bayesian_model import BayesianPrediction, BayesianReturnModel

MIN_TRAIN_ROWS = 30
MAX_LOSS_FRACTION = -0.9999


def net_log_return(position: float, actual_log_return: float, turnover: float, cost_rate: float) -> float:
    """Log growth of a position: compound in simple-return space, then deduct turnover costs."""
    simple = float(np.expm1(actual_log_return))
    return float(np.log1p(max(position * simple - turnover * cost_rate, MAX_LOSS_FRACTION)))


def _prepare_eval_frame(df_ohlcv: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Features + model target + next-open execution return, restricted to fully observed rows."""
    feat_df = build_stationary_features(df_ohlcv, horizon=horizon)
    bars = df_ohlcv.assign(ts=df_ohlcv["ts"].astype(str)).drop_duplicates("ts").sort_values("ts")
    opens = bars["open"].astype(float).to_numpy()
    pos_of = {ts: i for i, ts in enumerate(bars["ts"])}

    exec_ret = np.full(len(feat_df), np.nan)
    for row_i, ts in enumerate(feat_df["ts"].astype(str)):
        i = pos_of.get(ts)
        if i is not None and i + 1 + horizon < len(opens):
            exec_ret[row_i] = float(np.log(opens[i + 1 + horizon] / opens[i + 1]))
    feat_df = feat_df.assign(exec_return=exec_ret)
    return feat_df.dropna(subset=["target_return", "exec_return"]).reset_index(drop=True)


def _walk_forward_predictions(
    valid_df: pd.DataFrame,
    horizon: int,
    start_idx: int,
    retrain_every: int,
    train_window: int | None,
) -> Iterator[tuple[int, BayesianPrediction]]:
    """Yield (row index, prediction) every `horizon` rows, refitting every `retrain_every` rows.

    Training rows end `horizon` rows before the decision row, so no training target overlaps it.
    `train_window=None` uses an expanding window.
    """
    model: BayesianReturnModel | None = None
    last_fit = -(10**9)
    for idx in range(start_idx, len(valid_df), horizon):
        if model is None or idx - last_fit >= retrain_every:
            train_end = idx - horizon
            train_start = 0 if train_window is None else max(0, train_end - train_window)
            train_slice = valid_df.iloc[train_start:train_end]
            if len(train_slice) < MIN_TRAIN_ROWS:
                continue
            model = BayesianReturnModel()
            model.fit(train_slice)
            last_fit = idx
        yield idx, model.predict_row(valid_df.iloc[idx])


def _position_from_prediction(pred: BayesianPrediction, prev_pos: float, cost_rate: float) -> float:
    """Long-only exposure scaled by signal-to-noise, with a hold band below the cost threshold."""
    if pred.mean > cost_rate:
        snr = pred.mean / max(float(np.sqrt(pred.variance)), 1e-6)
        return float(np.clip(snr, 0.25, 1.0))
    if pred.mean <= 0.0:
        return 0.0
    return prev_pos


def _annualised_sharpe(log_returns: np.ndarray, periods_per_year: float) -> float:
    if len(log_returns) < 2:
        return 0.0
    std = float(np.std(log_returns, ddof=1))
    return float(np.mean(log_returns) / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0


def run_walk_forward_backtest(
    df_ohlcv: pd.DataFrame,
    horizon: int = 1,
    train_window: int = 120,
    step_size: int = 5,
    cost_bps: float = 15.0,
    timeframe: str = "1d",
    is_crypto: bool = False,
) -> dict[str, Any]:
    """Run strictly causal walk-forward validation on OHLCV data."""
    valid_df = _prepare_eval_frame(df_ohlcv, horizon)
    if len(valid_df) < train_window + horizon + 10:
        raise ValueError(
            f"Insufficient history for walk-forward backtest ({len(valid_df)} < {train_window + horizon + 10})"
        )

    cost_rate = cost_bps / 10000.0
    preds: list[float] = []
    targets: list[float] = []
    exec_rets: list[float] = []
    net_logs: list[float] = []
    eval_dates: list[str] = []
    prev_pos = 0.0

    for idx, pred in _walk_forward_predictions(valid_df, horizon, train_window + horizon, step_size, train_window):
        row = valid_df.iloc[idx]
        actual_exec = float(row["exec_return"])
        pos = _position_from_prediction(pred, prev_pos, cost_rate)
        net_logs.append(net_log_return(pos, actual_exec, abs(pos - prev_pos), cost_rate))
        prev_pos = pos
        preds.append(pred.mean)
        targets.append(float(row["target_return"]))
        exec_rets.append(actual_exec)
        eval_dates.append(str(row["ts"]))

    if not preds:
        raise ValueError("Walk-forward loop produced zero evaluation steps")

    preds_arr = np.asarray(preds, dtype=float)
    targets_arr = np.asarray(targets, dtype=float)
    exec_arr = np.asarray(exec_rets, dtype=float)
    nets_arr = np.asarray(net_logs, dtype=float)

    corr, pval = spearmanr(preds_arr, targets_arr)
    rank_ic = float(corr) if np.isfinite(corr) else 0.0
    rank_ic_p = float(pval) if np.isfinite(pval) else 1.0

    equity = np.exp(np.cumsum(nets_arr))
    running_max = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    dd_series = equity / running_max - 1.0
    periods_per_year = bars_per_year(timeframe, is_crypto) / horizon

    return {
        "n_steps": int(len(preds)),
        "horizon": int(horizon),
        "timeframe": timeframe,
        "periods_per_year": float(periods_per_year),
        "execution": "next_bar_open",
        "rank_ic": rank_ic,
        "rank_ic_pvalue": rank_ic_p,
        "directional_accuracy": float(np.mean((preds_arr > 0) == (targets_arr > 0))),
        "rmse": float(np.sqrt(np.mean((preds_arr - targets_arr) ** 2))),
        "cumulative_return": float(equity[-1] - 1.0),
        "annualized_sharpe": _annualised_sharpe(nets_arr, periods_per_year),
        "benchmark_return": float(np.exp(np.sum(exec_arr)) - 1.0),
        "benchmark_sharpe": _annualised_sharpe(exec_arr, periods_per_year),
        "max_drawdown": float(np.min(dd_series)),
        "cost_bps": float(cost_bps),
        "equity_curve": [
            {"ts": ts, "equity": float(eq), "drawdown": float(dd)}
            for ts, eq, dd in zip(eval_dates, equity, dd_series)
        ],
    }


def compute_accuracy_progression(
    df_ohlcv: pd.DataFrame,
    horizon: int = 1,
    step_size: int = 5,
    chunk_points: int = 12,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    """Measure expanding-window accuracy, RMSE, and cost-adjusted return progression on real data."""
    valid_df = _prepare_eval_frame(df_ohlcv, horizon)
    if len(valid_df) < 80:
        raise ValueError(f"Insufficient history for performance progression ({len(valid_df)} < 80)")

    min_train = 50
    cost_rate = cost_bps / 10000.0
    preds: list[float] = []
    targets: list[float] = []
    strat_logs: list[float] = []
    bench_logs: list[float] = []
    dates: list[str] = []
    prev_pos = 0.0

    for idx, pred in _walk_forward_predictions(valid_df, horizon, min_train + horizon, step_size, None):
        row = valid_df.iloc[idx]
        actual_exec = float(row["exec_return"])
        pos = 1.0 if pred.mean > 0 else 0.0
        strat_logs.append(net_log_return(pos, actual_exec, abs(pos - prev_pos), cost_rate))
        bench_logs.append(actual_exec)  # Buy & Hold over the identical bars
        prev_pos = pos
        preds.append(pred.mean)
        targets.append(float(row["target_return"]))
        dates.append(str(row["ts"]))

    if len(preds) < 10:
        raise ValueError("Not enough evaluation steps for progression")

    p_arr = np.asarray(preds, dtype=float)
    a_arr = np.asarray(targets, dtype=float)
    strat_cum = np.cumsum(np.asarray(strat_logs, dtype=float))
    bench_cum = np.cumsum(np.asarray(bench_logs, dtype=float))
    hits = (p_arr > 0) == (a_arr > 0)
    sq_err = (p_arr - a_arr) ** 2

    win = max(10, len(preds) // max(chunk_points, 4))
    sample_indices = np.linspace(win, len(preds), min(chunk_points, len(preds) - win + 1), dtype=int)
    sample_indices = sorted(set(int(i) for i in sample_indices if i >= win))

    progression = []
    for end_i in sample_indices:
        progression.append(
            {
                "ts": dates[end_i - 1],
                "rolling_accuracy_pct": round(float(np.mean(hits[end_i - win : end_i]) * 100.0), 2),
                "cumulative_accuracy_pct": round(float(np.mean(hits[:end_i]) * 100.0), 2),
                "rolling_rmse_bps": round(float(np.sqrt(np.mean(sq_err[end_i - win : end_i])) * 10000.0), 2),
                "strategy_return_pct": round(float(np.expm1(strat_cum[end_i - 1]) * 100.0), 2),
                "benchmark_return_pct": round(float(np.expm1(bench_cum[end_i - 1]) * 100.0), 2),
            }
        )

    first, last = progression[0], progression[-1]
    return {
        "n_bars": int(len(df_ohlcv)),
        "n_eval_steps": int(len(preds)),
        "cost_bps": float(cost_bps),
        "initial_accuracy_pct": first["rolling_accuracy_pct"],
        "latest_accuracy_pct": last["rolling_accuracy_pct"],
        "accuracy_delta_pct": round(last["rolling_accuracy_pct"] - first["rolling_accuracy_pct"], 2),
        "initial_rmse_bps": first["rolling_rmse_bps"],
        "latest_rmse_bps": last["rolling_rmse_bps"],
        "rmse_reduction_bps": round(first["rolling_rmse_bps"] - last["rolling_rmse_bps"], 2),
        "progression": progression,
    }

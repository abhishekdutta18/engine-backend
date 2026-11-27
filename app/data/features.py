"""Causal, stationary quantitative feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "wilder_rsi_14",
    "atr_14_pct",
    "hv_20",
    "bb_pct_b",
    "bb_width",
    "macd_hist_pct",
    "vol_z_20",
]


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder RSI using exponential smoothing (alpha=1/period) with zero-division guard."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0 -> 100; when both == 0 -> 50
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    rsi = rsi.where(~(avg_loss == 0.0), 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi.fillna(50.0)


def mad_winsorize(series: pd.Series, n_mad: float = 3.5) -> pd.Series:
    """Robustly winsorize outliers using Median Absolute Deviation."""
    med = series.median()
    mad = (series - med).abs().median()
    if not np.isfinite(mad) or mad <= 1e-12:
        return series
    scale = 1.4826 * mad * n_mad
    return series.clip(lower=med - scale, upper=med + scale)


def detect_corporate_action_jumps(df: pd.DataFrame, max_abs_log_jump: float = 0.35) -> list[str]:
    """Identify dates with single-bar log-return jumps exceeding threshold (potential unadjusted split/bonus)."""
    if df.empty or len(df) < 2:
        return []
    log_rets = np.log(df["close"].astype(float)).diff().abs()
    flagged = df.loc[log_rets > max_abs_log_jump, "ts"]
    return [str(t) for t in flagged.tolist()]


def compute_beta_residual_returns(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Compute strictly causal idiosyncratic returns: r_asset - beta_{t-1} * r_bench."""
    aligned = pd.concat([asset_returns.rename("a"), benchmark_returns.rename("b")], axis=1).dropna()
    if len(aligned) < window:
        return asset_returns

    cov = aligned["a"].rolling(window, min_periods=window).cov(aligned["b"]).shift(1)
    var = aligned["b"].rolling(window, min_periods=window).var(ddof=1).shift(1).replace(0.0, np.nan)
    beta = (cov / var).clip(lower=-3.0, upper=3.0).fillna(1.0)
    return (aligned["a"] - beta * aligned["b"]).reindex(asset_returns.index)


def build_stationary_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build strictly causal stationary features and forward log-return targets.

    Rows at the tail where future `horizon` bars are not yet observed have
    `target_return = NaN` so live inference never leaks future prices.
    """
    if df.empty or len(df) < 30:
        return pd.DataFrame(columns=["ts", "close"] + FEATURE_COLUMNS + ["target_return"])

    out = pd.DataFrame(index=df.index)
    out["ts"] = df["ts"].astype(str)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)
    out["close"] = close

    log_close = np.log(close)
    out["ret_1d"] = log_close.diff(1)
    out["ret_5d"] = log_close.diff(5)
    out["ret_20d"] = log_close.diff(20)

    # Wilder RSI(14) centered around 0 in [-0.5, 0.5] for linear/Bayesian stability
    out["wilder_rsi_14"] = (wilder_rsi(close, 14) - 50.0) / 100.0

    # Wilder ATR(14) normalized by close
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    out["atr_14_pct"] = atr_14 / close

    # Annualized 20d realized volatility of log returns
    out["hv_20"] = out["ret_1d"].rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_span = (bb_upper - bb_lower).replace(0.0, np.nan)
    out["bb_pct_b"] = ((close - bb_lower) / bb_span).fillna(0.5)
    out["bb_width"] = (bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)

    # MACD(12, 26, 9) histogram normalized by close
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_pct"] = (macd - signal) / close

    # Causal rolling volume z-score
    log_vol = np.log1p(volume.clip(lower=0.0))
    vol_mean = log_vol.rolling(20, min_periods=20).mean()
    vol_std = log_vol.rolling(20, min_periods=20).std(ddof=1).replace(0.0, np.nan)
    out["vol_z_20"] = ((log_vol - vol_mean) / vol_std).fillna(0.0)

    # Forward h-step log-return target (strictly NaN for the last `horizon` bars)
    out["target_return"] = log_close.shift(-horizon) - log_close

    # Drop warmup rows where features are NaN, keeping live tail rows (where only target_return is NaN)
    out = out.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return out

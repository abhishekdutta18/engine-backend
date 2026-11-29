"""Causal, stationary quantitative feature engineering (27-feature factor set)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.timeframes import bars_per_year

FEATURE_COLUMNS = [
    "ret_1d",
    "ret_2d",
    "ret_5d",
    "ret_20d",
    "mom_accel",
    "wilder_rsi_14",
    "wilder_rsi_6",
    "stoch_k_14",
    "williams_r_14",
    "atr_14_pct",
    "hv_10",
    "hv_20",
    "vol_regime_ratio",
    "parkinson_vol_20",
    "garman_klass_20",
    "bb_pct_b",
    "bb_width",
    "macd_hist_pct",
    "ma20_bias",
    "ma50_bias",
    "donchian_pos_20",
    "ret_skew_20",
    "ret_kurt_20",
    "ret_autocorr_20",
    "vol_z_20",
    "obv_z_20",
    "amihud_illiq_20",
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
    beta = (cov / var).clip(lower=-3.0, upper=3.0)
    return (aligned["a"] - beta * aligned["b"]).reindex(asset_returns.index)


def _rolling_z(series: pd.Series, window: int = 20) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=1).replace(0.0, np.nan)
    return ((series - mean) / std).fillna(0.0)


def build_stationary_features(
    df: pd.DataFrame, horizon: int = 1, timeframe: str = "1d", is_crypto: bool = False
) -> pd.DataFrame:
    """Build 27 strictly causal stationary features and forward log-return targets.

    Rows at the tail where future `horizon` bars are not yet observed have
    `target_return = NaN` so live inference never leaks future prices.
    """
    if df.empty or len(df) < 55:
        return pd.DataFrame(columns=["ts", "close"] + FEATURE_COLUMNS + ["target_return"])

    out = pd.DataFrame(index=df.index)
    ann_bars = bars_per_year(timeframe, is_crypto)
    out["ts"] = df["ts"].astype(str)
    open_p = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    out["close"] = close

    log_close = np.log(close)
    out["ret_1d"] = log_close.diff(1)
    out["ret_2d"] = log_close.diff(2)
    out["ret_5d"] = log_close.diff(5)
    out["ret_20d"] = log_close.diff(20)
    out["mom_accel"] = out["ret_5d"] - (out["ret_20d"] / 4.0)

    # Oscillators
    out["wilder_rsi_14"] = (wilder_rsi(close, 14) - 50.0) / 100.0
    out["wilder_rsi_6"] = (wilder_rsi(close, 6) - 50.0) / 100.0

    low_14 = low.rolling(14, min_periods=14).min()
    high_14 = high.rolling(14, min_periods=14).max()
    span_14 = (high_14 - low_14).replace(0.0, np.nan)
    out["stoch_k_14"] = ((close - low_14) / span_14).fillna(0.5) - 0.5
    out["williams_r_14"] = ((high_14 - close) / span_14).fillna(0.5)

    # Volatility & range estimators
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    out["atr_14_pct"] = atr_14 / close

    out["hv_10"] = out["ret_1d"].rolling(10, min_periods=10).std(ddof=1) * np.sqrt(ann_bars)
    out["hv_20"] = out["ret_1d"].rolling(20, min_periods=20).std(ddof=1) * np.sqrt(ann_bars)
    out["vol_regime_ratio"] = (out["hv_10"] / out["hv_20"].replace(0.0, np.nan)).fillna(1.0) - 1.0

    hl_log = np.log((high / low).clip(lower=1e-6))
    co_log = np.log((close / open_p).clip(lower=1e-6))
    parkinson_var = (hl_log**2).rolling(20, min_periods=20).mean() / (4.0 * np.log(2.0))
    out["parkinson_vol_20"] = np.sqrt(parkinson_var.clip(lower=0.0) * ann_bars)
    gk_bar = 0.5 * (hl_log**2) - (2.0 * np.log(2.0) - 1.0) * (co_log**2)
    out["garman_klass_20"] = np.sqrt(gk_bar.rolling(20, min_periods=20).mean().clip(lower=0.0) * ann_bars)

    # Trend, channels & distance
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_span = (bb_upper - bb_lower).replace(0.0, np.nan)
    out["bb_pct_b"] = ((close - bb_lower) / bb_span).fillna(0.5)
    out["bb_width"] = (bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_pct"] = (macd - signal) / close

    ma50 = close.rolling(50, min_periods=50).mean()
    out["ma20_bias"] = (close / bb_mid.replace(0.0, np.nan)) - 1.0
    out["ma50_bias"] = (close / ma50.replace(0.0, np.nan)) - 1.0

    low_20 = low.rolling(20, min_periods=20).min()
    high_20 = high.rolling(20, min_periods=20).max()
    out["donchian_pos_20"] = ((close - low_20) / (high_20 - low_20).replace(0.0, np.nan)).fillna(0.5) - 0.5

    # Higher-order return statistics
    out["ret_skew_20"] = out["ret_1d"].rolling(20, min_periods=20).skew().fillna(0.0).clip(-3.0, 3.0)
    out["ret_kurt_20"] = out["ret_1d"].rolling(20, min_periods=20).kurt().fillna(0.0).clip(-2.0, 10.0)
    out["ret_autocorr_20"] = (
        out["ret_1d"].rolling(20, min_periods=20).corr(out["ret_1d"].shift(1)).fillna(0.0).clip(-1.0, 1.0)
    )

    # Volume & liquidity flow
    log_vol = np.log1p(volume.clip(lower=0.0))
    out["vol_z_20"] = _rolling_z(log_vol, 20)

    sign = np.sign(out["ret_1d"].fillna(0.0))
    obv = (sign * volume).cumsum()
    out["obv_z_20"] = _rolling_z(obv, 20)

    dollar_vol = (close * volume).clip(lower=1.0)
    illiq = np.log1p((out["ret_1d"].abs() / dollar_vol) * 1e6)
    out["amihud_illiq_20"] = _rolling_z(illiq, 20)

    # Forward h-step log-return target (strictly NaN for the last `horizon` bars)
    out["target_return"] = log_close.shift(-horizon) - log_close

    out = out.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return out

"""Does the regime call separate future index outcomes? (spec Phase 2 validation)

For each regime: how often it occurred, and the forward index return / volatility over the
next `horizon` sessions. Forward windows overlap, so treat t-stats as optimistic; the
honest read is whether regimes rank in the direction the corridors assume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def forward_returns(index_close: pd.Series, horizon: int) -> pd.Series:
    """log(P_{t+h} / P_t); NaN for the last `horizon` rows (no look-ahead into missing data)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return np.log(index_close.shift(-horizon) / index_close)


def evaluate_regimes(history: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    """Per-regime count, share, mean / median forward return, hit rate and annualised forward vol."""
    fwd = forward_returns(history["index_close"], horizon)
    daily = np.log(history["index_close"]).diff()
    fwd_vol = daily[::-1].rolling(horizon).std()[::-1].shift(-1) * np.sqrt(TRADING_DAYS)
    df = pd.DataFrame({"regime": history["regime"], "fwd": fwd, "fwd_vol": fwd_vol}).dropna(subset=["fwd"])
    if df.empty:
        return pd.DataFrame(columns=["days", "share", "mean_fwd", "median_fwd", "hit_rate", "fwd_vol"])
    grouped = df.groupby("regime")
    out = pd.DataFrame({
        "days": grouped.size(),
        "share": grouped.size() / len(df),
        "mean_fwd": grouped["fwd"].mean(),
        "median_fwd": grouped["fwd"].median(),
        "hit_rate": grouped["fwd"].apply(lambda s: float((s > 0).mean())),
        "fwd_vol": grouped["fwd_vol"].mean(),
    })
    out.loc["ALL"] = [len(df), 1.0, df["fwd"].mean(), df["fwd"].median(), float((df["fwd"] > 0).mean()),
                      df["fwd_vol"].mean()]
    return out.sort_values("mean_fwd")

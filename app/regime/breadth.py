"""Cross-sectional breadth B_t from an end-of-day universe panel (spec Section 1.1, Tier A).

Inputs are wide DataFrames (date x symbol). Missing values mean "not trading / not in data"
and are excluded per day rather than filled, so listing gaps never fake a decliner.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.regime.config import BREADTH_WEIGHTS, CORR_WINDOW, PARTICIPATION_SPAN, Z_WINDOW


def participation(closes: pd.DataFrame, span: int = PARTICIPATION_SPAN) -> pd.Series:
    """Share of symbols (with data that day) closing above their EMA."""
    ema = closes.ewm(span=span, adjust=False, min_periods=1).mean()
    has_data = closes.notna()
    above = (closes > ema) & has_data
    return above.sum(axis=1) / has_data.sum(axis=1).replace(0, np.nan)


def log_trin(closes: pd.DataFrame, volumes: pd.DataFrame) -> pd.Series:
    """tau = -ln( (A/D) / (V_A/V_D) ), positive when volume confirms advancers.

    Laplace-smoothed: +1 on each count and one average stock's volume on each volume side, so
    all-up or all-down days stay finite and read neutral when per-stock volume is even.
    """
    rets = closes.pct_change(fill_method=None)
    adv, dec = rets > 0, rets < 0
    vol = volumes.where(rets.notna())
    n_traded = rets.notna().sum(axis=1).replace(0, np.nan)
    v_bar = vol.sum(axis=1) / n_traded
    a = adv.sum(axis=1) + 1.0
    d = dec.sum(axis=1) + 1.0
    va = vol.where(adv).sum(axis=1) + v_bar
    vd = vol.where(dec).sum(axis=1) + v_bar
    return -np.log((a / d) / (va / vd))


def dispersion(returns: pd.DataFrame) -> pd.Series:
    """Cross-sectional standard deviation of returns (population form, ddof=0)."""
    return returns.std(axis=1, ddof=0)


def avg_correlation(returns: pd.DataFrame, window: int = CORR_WINDOW) -> pd.Series:
    """Average pairwise correlation in O(N) per window, equal weights over complete-data symbols.

    rho = (var_p - sum w^2 s_i^2) / ((sum w s_i)^2 - sum w^2 s_i^2)
    """
    out = pd.Series(np.nan, index=returns.index)
    values = returns.to_numpy()
    for end in range(window, len(returns) + 1):
        block = values[end - window:end]
        block = block[:, ~np.isnan(block).any(axis=0)]
        n = block.shape[1]
        if n < 2:
            continue
        w = 1.0 / n
        s = block.std(axis=0, ddof=1)
        var_p = block.mean(axis=1).var(ddof=1)
        own = (w * w * s * s).sum()
        denom = (w * s).sum() ** 2 - own
        if denom > 0:
            out.iloc[end - 1] = (var_p - own) / denom
    return out


def _zscore(series: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=1)
    return (series - mean) / std.replace(0, np.nan)


def breadth_frame(closes: pd.DataFrame, volumes: pd.DataFrame) -> pd.DataFrame:
    """All breadth components plus the composite B_t = tanh(w1 z(P) + w2 z(tau) - w3 z(rho))."""
    returns = np.log(closes).diff()
    frame = pd.DataFrame({
        "participation": participation(closes),
        "log_trin": log_trin(closes, volumes),
        "dispersion": dispersion(returns),
        "avg_corr": avg_correlation(returns),
    })
    w1, w2, w3 = BREADTH_WEIGHTS
    raw = w1 * _zscore(frame["participation"]) + w2 * _zscore(frame["log_trin"]) - w3 * _zscore(frame["avg_corr"])
    frame["breadth"] = np.tanh(raw)
    return frame

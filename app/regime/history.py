"""Causal day-by-day regime history. Each row uses only data up to and including its date.

The live endpoint takes the last row; the backtest uses every row. One code path, so what
the backtest measures is what the endpoint reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.regime.breadth import breadth_frame
from app.regime.config import (
    DEFAULT_STRESS_POLICY,
    DISPERSION_SMOOTH,
    FLAG_MEDIAN_WINDOW,
    HYSTERESIS_K,
    INDEX_TREND_SPAN,
    RHO_HIGH_QUANTILE,
    VIX_MEAN_WINDOW,
    VR_Q,
    VR_WINDOW,
)
from app.regime.persistence import (
    apply_hysteresis,
    classify_persistence,
    variance_ratio,
)
from app.regime.regime import classify_regime
from app.regime.store import UniversePanel

MEDIAN_MIN_PERIODS = VR_WINDOW // 2


def index_series(panel: UniversePanel) -> tuple[pd.Series, str]:
    """Benchmark close, or an equal-weight universe index when the benchmark is not stored."""
    if len(panel.index_close) > 0:
        return panel.index_close.reindex(panel.closes.index).ffill(), "benchmark"
    proxy = panel.closes.pct_change(fill_method=None).mean(axis=1).fillna(0).add(1).cumprod()
    return proxy, "equal_weight_proxy"


def persistence_series(index_close: pd.Series) -> pd.DataFrame:
    """Rolling VR(q) and z* on trailing VR_WINDOW log returns, raw and hysteresis-filtered states."""
    rets = np.log(index_close).diff()
    vr = pd.Series(np.nan, index=index_close.index)
    z = pd.Series(np.nan, index=index_close.index)
    values = rets.to_numpy()
    for end in range(VR_WINDOW + 1, len(values) + 1):
        window = values[end - VR_WINDOW:end]
        if np.isfinite(window).sum() >= VR_WINDOW * 0.9:
            vr.iloc[end - 1], z.iloc[end - 1] = variance_ratio(window, q=VR_Q)
    raw = [classify_persistence(v) for v in z.to_numpy()]
    return pd.DataFrame({"vr": vr, "z": z, "raw_state": raw, "state": apply_hysteresis(raw, k=HYSTERESIS_K)},
                        index=index_close.index)


def vix_vts_series(vix: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """VTS proxy mean(VIX, 20d)/VIX - 1, aligned to `index`; NaN where VIX is missing."""
    if len(vix) == 0:
        return pd.Series(np.nan, index=index)
    v = vix.reindex(index).ffill()
    return v.rolling(VIX_MEAN_WINDOW, min_periods=VIX_MEAN_WINDOW).mean() / v - 1.0


def flag_series(frame: pd.DataFrame, index_close: pd.Series) -> pd.DataFrame:
    corr_window = frame["avg_corr"].rolling(FLAG_MEDIAN_WINDOW, min_periods=MEDIAN_MIN_PERIODS)
    corr_med = corr_window.median()
    corr_high = corr_window.quantile(RHO_HIGH_QUANTILE)
    disp = frame["dispersion"].rolling(DISPERSION_SMOOTH).mean()
    disp_med = disp.rolling(FLAG_MEDIAN_WINDOW, min_periods=MEDIAN_MIN_PERIODS).median()
    ema = index_close.ewm(span=INDEX_TREND_SPAN, adjust=False).mean()
    return pd.DataFrame({
        "rho_low": frame["avg_corr"] < corr_med,
        "rho_high": frame["avg_corr"] > corr_high,
        "dispersion_high": disp > disp_med,
        "index_trend_up": index_close > ema,
    })


def classify_row(row: pd.Series, vts: float | None,
                 stress_policy: str = DEFAULT_STRESS_POLICY) -> tuple[str, tuple[float, float], tuple[str, ...]]:
    call = classify_regime(float(row["breadth"]), row["state"], vts, bool(row["rho_high"]),
                           bool(row["rho_low"]), bool(row["dispersion_high"]), bool(row["index_trend_up"]),
                           stress_policy=stress_policy)
    return call.name, call.corridor, call.reasons


def regime_history(panel: UniversePanel, stress_policy: str = DEFAULT_STRESS_POLICY) -> pd.DataFrame:
    """Per-date breadth, persistence, VIX-based VTS, flags and regime; rows without breadth are dropped."""
    frame = breadth_frame(panel.closes, panel.volumes)
    index_close, _ = index_series(panel)
    hist = frame.join(persistence_series(index_close)).join(flag_series(frame, index_close))
    hist["vts"] = vix_vts_series(panel.vix, hist.index)
    hist["index_close"] = index_close
    hist = hist[np.isfinite(hist["breadth"])].copy()
    calls = [classify_row(row, None if pd.isna(row["vts"]) else float(row["vts"]), stress_policy)
             for _, row in hist.iterrows()]
    hist["regime"] = [c[0] for c in calls]
    hist["corridor_low"] = [c[1][0] for c in calls]
    hist["corridor_high"] = [c[1][1] for c in calls]
    return hist

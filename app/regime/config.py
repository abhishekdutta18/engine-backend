"""Regime-signal parameters (spec Sections 1 and 4). Calibrate here, never inline in the maths."""

from __future__ import annotations

# Breadth (1.1)
PARTICIPATION_SPAN = 50  # EMA span for "trading above trend"
Z_WINDOW = 60  # rolling z-score window for breadth components
CORR_WINDOW = 60  # window for the O(N) average-correlation estimate
BREADTH_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)  # participation, log-TRIN, -avg_corr; calibrate in backtest

# Persistence (1.2)
VR_WINDOW = 250  # daily returns
VR_Q = 5
VR_Z_GATE = 1.96  # 95% two-sided
HYSTERESIS_K = 3  # sessions a new state must hold before it takes effect
HYSTERESIS_LOOKBACK = 60  # sessions of raw states replayed to find the current effective state

# Term structure (1.3)
MIN_DTE_FOR_NEAR = 2  # below this, near-expiry IV is distorted; use next vs month-after
VIX_MEAN_WINDOW = 20

# Regime flags (4)
FLAG_MEDIAN_WINDOW = 250  # "low correlation" / "high dispersion" are judged against this median
RHO_HIGH_QUANTILE = 0.80  # stress needs avg correlation above this trailing percentile
DISPERSION_SMOOTH = 20
INDEX_TREND_SPAN = 50

# Data sufficiency
MIN_SYMBOLS = 20
MIN_DAYS = VR_WINDOW + HYSTERESIS_LOOKBACK

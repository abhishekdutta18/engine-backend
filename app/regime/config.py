"""Regime-signal parameters (spec Sections 1 and 4). Calibrate here, never inline in the maths."""

from __future__ import annotations

import os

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

# Freshness (API): the daily refresh runs after the close; beyond this many business days the
# endpoint reports status "stale" (data still returned). Exchange holidays count as days.
STALE_AFTER_BUSINESS_DAYS = 2
MARKET_TIMEZONE = "Asia/Kolkata"

# Stress policy (4): which corridor a breadth collapse maps to. 10y NIFTY 500 backtest
# (Nov 2017 - Nov 2026): spec Sharpe 0.83 / max DD -13.3%, trim 0.73 / -20.5%,
# trend_gated 0.84 / -12.6%; no de-risking at all 0.65 / -25.3%. One real crash (2020) decides it.
STRESS_POLICIES = ("spec", "trim", "trend_gated")
DEFAULT_STRESS_POLICY = os.getenv("ENGINE_STRESS_POLICY", "trend_gated").strip().lower()
if DEFAULT_STRESS_POLICY not in STRESS_POLICIES:
    raise ValueError(f"ENGINE_STRESS_POLICY must be one of {STRESS_POLICIES}, got {DEFAULT_STRESS_POLICY!r}")

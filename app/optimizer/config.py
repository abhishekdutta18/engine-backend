"""Optimizer parameters (spec Sections 5 and 12). Change values here, never inline in the maths."""

from __future__ import annotations

RISK_AVERSION = 2.5  # gamma in the mean-variance objective (horizon return units)
VOL_TARGET = 0.13  # S2: annualised; spec range 12-15%
DEFAULT_HORIZON_DAYS = 20  # trading days that expected returns and the variance term refer to
TRADING_DAYS_PER_YEAR = 252
CALENDAR_PER_TRADING_DAY = 365 / 252  # Black-76 theta is per calendar day

# Soft-constraint penalties. The spec orders them vol > delta > convexity; their sizes must also
# respect units: one unit of index delta adds ~sigma_index (~0.2) of annual vol, so the vol
# penalty must exceed ~5x the delta penalty for the vol target really to be given up last.
PENALTY_VOL = 1000.0
PENALTY_DELTA = 10.0
PENALTY_CONVEXITY = 1.0
SLACK_ALERT = 1e-6  # any slack above this is logged and reported (spec: "logged and alerted")

DELIVERY_SELL_BUDGET = 0.10  # H5: max share of delivery value sold per session before regime confirmation

# S3 convexity floor Gamma_min(VTS), in gamma_1pct units (change in delta, as a share of equity,
# per 1% index move). The spec names the floor but not its values; these are conservative
# defaults: no net short gamma in backwardation or when VTS is unknown, bounded short gamma in
# contango. VERIFY BEFORE LIVE.
GAMMA_FLOOR_BACKWARDATION = 0.0
GAMMA_FLOOR_CONTANGO = -0.02

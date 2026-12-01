"""Risk-ledger parameters (spec Section 12). Change values here, never inline in the maths.

Regulatory figures are not used by the Phase 1 ledger; they live with the cost model and
execution gateway in later phases.
"""

from __future__ import annotations

# Effective beta (spec 2)
BLUME_WEIGHT = 0.67  # shrunk beta = BLUME_WEIGHT * raw + (1 - BLUME_WEIGHT) * 1.0
BETA_WINDOW = 120  # trading days
OMEGA_FLOOR = 0.25  # share of downside-beta premium kept even in strong breadth
OMEGA_SCALE = 0.15  # breadth width of the sigmoid blend

# Margin (spec 3, H1)
ALPHA_BUF = 0.70  # max share of stressed usable margin that SPAN+ELM may consume
SPAN_STRESS_MULT = 1.5
HAIRCUT_STRESS_PP = 0.10  # haircuts rise by 10 percentage points under stress
COLLATERAL_STRESS_SHOCK = -0.10  # collateral prices fall 10% x downside beta

# Stress (spec 7, H2)
STRESS_LOSS_MAX = 0.04  # worst scenario loss as a share of equity

# Capital floor (spec 11)
FUT_STEP_MAX = 0.15  # one futures lot may move delta by at most 15% of equity

# Pricing
RISK_FREE_RATE = 0.065

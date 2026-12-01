"""Black-76 pricing and Greeks on the futures/forward price (spec Sections 2 and 7).

Using F instead of spot keeps dividend and carry inside F, and makes n*L*F*Delta_F equal to
the spec's n*L*S*Delta_S, because Delta_S = Delta_F * F/S (likewise Gamma_S*S^2 = Gamma_F*F^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

CALL_TYPES = frozenset({"CE", "CALL", "C"})
PUT_TYPES = frozenset({"PE", "PUT", "P"})
MIN_T_YEARS = 1e-5
MIN_VOL = 1e-4
DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class OptionValue:
    """Price and Greeks for one option unit.

    delta/gamma are w.r.t. F, vega is per 1 volatility point, theta is per calendar day.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float


def is_call(option_type: str) -> bool:
    """True for a call, False for a put; raises on anything else."""
    kind = option_type.upper()
    if kind in CALL_TYPES:
        return True
    if kind in PUT_TYPES:
        return False
    raise ValueError(f"unknown option_type {option_type!r}; expected CE or PE")


def black76(forward: float, strike: float, t_years: float, rate: float, vol: float, option_type: str) -> OptionValue:
    """Black-76 European option value and Greeks."""
    if forward <= 0.0 or strike <= 0.0:
        raise ValueError("forward and strike must be positive")
    call = is_call(option_type)
    t = max(float(t_years), MIN_T_YEARS)
    sigma = max(float(vol), MIN_VOL)
    sqrt_t = math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-rate * t)
    pdf_d1 = float(norm.pdf(d1))

    if call:
        price = disc * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
        delta = disc * norm.cdf(d1)
    else:
        price = disc * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))
        delta = -disc * norm.cdf(-d1)

    gamma = disc * pdf_d1 / (forward * sigma * sqrt_t)
    vega = disc * forward * pdf_d1 * sqrt_t / 100.0
    # dV/dt holding F fixed: decay of time value plus the discount-factor drift (r * V).
    theta = (-disc * forward * pdf_d1 * sigma / (2.0 * sqrt_t) + rate * price) / DAYS_PER_YEAR
    return OptionValue(float(price), float(delta), float(gamma), float(vega), float(theta))

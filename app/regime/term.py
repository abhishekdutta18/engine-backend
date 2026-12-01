"""Futures roll yield and index volatility term structure (spec Section 1.3).

VTS uses index options only. Near expiry (DTE < 2) the near IV is distorted, so next vs.
month-after is used; with no usable chain, India VIX vs. its recent mean is the fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.regime.config import MIN_DTE_FOR_NEAR

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class TermValue:
    value: float | None
    source: str  # "chain", "chain_next", "vix" or "unknown"


def _positive(*values: float | None) -> bool:
    return all(v is not None and math.isfinite(v) and v > 0 for v in values)


def roll_yield(f_near: float, f_next: float, days_between: float) -> float:
    """Annualised calendar-spread yield (F_next - F_near) / F_near * 365 / days."""
    if not _positive(f_near, f_next, days_between):
        raise ValueError("futures prices and days_between must be positive")
    return (f_next - f_near) / f_near * DAYS_PER_YEAR / days_between


def vol_term_structure(
    iv_near: float | None = None,
    iv_next: float | None = None,
    dte_near: float | None = None,
    iv_month_after: float | None = None,
    vix: float | None = None,
    vix_mean: float | None = None,
) -> TermValue:
    """VTS = IV(far)/IV(near) - 1. Positive = contango (normal), negative = backwardation (stress)."""
    near_usable = dte_near is None or dte_near >= MIN_DTE_FOR_NEAR
    if near_usable and _positive(iv_near, iv_next):
        return TermValue(iv_next / iv_near - 1.0, "chain")  # type: ignore[operator]
    if not near_usable and _positive(iv_next, iv_month_after):
        return TermValue(iv_month_after / iv_next - 1.0, "chain_next")  # type: ignore[operator]
    if _positive(vix, vix_mean):
        # Elevated VIX vs. its own mean behaves like backwardation; same sign convention as VTS.
        return TermValue(vix_mean / vix - 1.0, "vix")  # type: ignore[operator]
    return TermValue(None, "unknown")

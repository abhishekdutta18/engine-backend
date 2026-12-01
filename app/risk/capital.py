"""Capital floor (spec Section 11): disable sleeves whose smallest trade is too coarse.

Computed from live lot size, price and equity, never from a fixed rupee threshold, because
lot sizes and index levels change.
"""

from __future__ import annotations

from app.risk.config import FUT_STEP_MAX


def futures_lot_step(lot_size: int, price: float, equity: float) -> float:
    """Change in portfolio delta (share of equity) from one index futures lot."""
    if lot_size <= 0 or price <= 0.0 or equity <= 0.0:
        raise ValueError("lot_size, price and equity must be positive")
    return lot_size * price / equity


def sleeve_status(lot_size: int, price: float, equity: float, max_step: float = FUT_STEP_MAX) -> dict[str, bool]:
    """Which sleeves the engine may use. Futures are off when one lot exceeds `max_step` of equity;
    delta is then adjusted with index ETFs or defined-risk option spreads instead."""
    return {
        "index_etf": True,
        "delivery": True,
        "futures": futures_lot_step(lot_size, price, equity) <= max_step,
        "options": True,
    }

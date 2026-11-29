"""Pure paper-trade exit rules: stop/target detection, gap fills, and cost-adjusted returns.

Conservative conventions:
- When one bar touches both stop and target, the stop is assumed to fill first.
- A stop is a market order once triggered, so a gap through it fills at the bar's open
  (long: min(open, stop); short: max(open, stop)), never at the more favourable stop price.
- A target is a resting limit, so it fills at the target price.
"""

from __future__ import annotations

SL_HIT = "SL_HIT"
TARGET_HIT = "TARGET_HIT"


def realized_return_pct(entry: float, exit_price: float, is_long: bool, cost_bps: float) -> float:
    """Signed percentage return after deducting the round-trip cost (in bps)."""
    if entry <= 0:
        raise ValueError("entry price must be positive")
    gross = (exit_price / entry - 1.0) if is_long else (entry - exit_price) / entry
    return round(gross * 100.0 - cost_bps / 100.0, 4)


def evaluate_bar_exit(
    bar_open: float, high: float, low: float, stop_loss: float, target: float, is_long: bool
) -> tuple[str, float] | None:
    """Return (status, fill_price) if an OHLC bar triggers the stop or target, else None."""
    if is_long:
        if low <= stop_loss:
            return SL_HIT, min(bar_open, stop_loss)
        if high >= target:
            return TARGET_HIT, target
        return None
    if high >= stop_loss:
        return SL_HIT, max(bar_open, stop_loss)
    if low <= target:
        return TARGET_HIT, target
    return None


def evaluate_tick_exit(price: float, stop_loss: float, target: float, is_long: bool) -> tuple[str, float] | None:
    """Return (status, fill_price) if a traded price triggers the stop (filled at that price) or target."""
    if is_long:
        if price <= stop_loss:
            return SL_HIT, price
        if price >= target:
            return TARGET_HIT, target
        return None
    if price >= stop_loss:
        return SL_HIT, price
    if price <= target:
        return TARGET_HIT, target
    return None

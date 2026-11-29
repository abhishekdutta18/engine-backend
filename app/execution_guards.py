"""Pure broker-state checks used before live order placement and by the kill switch."""

from __future__ import annotations

from typing import Any

TERMINAL_ORDER_STATUSES = frozenset({"complete", "rejected", "cancelled"})


def _qty(row: dict[str, Any], *fields: str) -> int:
    total = 0
    for field in fields:
        try:
            total += int(float(row.get(field) or 0))
        except (TypeError, ValueError):
            continue
    return total


def available_delivery_quantity(
    instrument_token: str, holdings: list[dict[str, Any]], positions: list[dict[str, Any]]
) -> int:
    """Shares that can be sold on product D without creating a naked delivery short.

    Counts settled + T1 DEMAT holdings plus today's net delivery (product D) position for the instrument.
    """
    held = sum(
        _qty(h, "quantity", "t1_quantity") for h in holdings if h.get("instrument_token") == instrument_token
    )
    day_delivery = sum(
        _qty(p, "quantity")
        for p in positions
        if p.get("instrument_token") == instrument_token and str(p.get("product", "")).upper() == "D"
    )
    return max(held + day_delivery, 0)


def open_order_ids(order_book: list[dict[str, Any]]) -> list[str]:
    """Order ids that are still working at the broker (not complete/rejected/cancelled)."""
    return [
        str(o["order_id"])
        for o in order_book
        if o.get("order_id") and str(o.get("status", "")).strip().lower() not in TERMINAL_ORDER_STATUSES
    ]

"""Assemble the read-only risk ledger report (spec Phase 1: Sections 2, 3, 7, 11).

Nothing here places or suggests orders. Required margin comes from the caller (the broker's
basket-margin API is the authority); when it is missing, the margin check reports "unknown"
instead of guessing.
"""

from __future__ import annotations

import math
from typing import Any

from app.risk.capital import futures_lot_step, sleeve_status
from app.risk.collateral import CollateralItem, margin_check, stressed_usable_margin, usable_margin
from app.risk.exposure import risk_vector
from app.risk.positions import DeliveryHolding, FuturePosition, IndexHolding, OptionPosition, Portfolio
from app.risk.schemas import RiskLedgerRequest
from app.risk.stress import StressReport, stress_report


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def portfolio_from_request(req: RiskLedgerRequest) -> Portfolio:
    return Portfolio(
        equity=req.equity,
        index=tuple(IndexHolding(**h.model_dump()) for h in req.index),
        delivery=tuple(DeliveryHolding(**h.model_dump()) for h in req.delivery),
        futures=tuple(FuturePosition(**f.model_dump()) for f in req.futures),
        options=tuple(OptionPosition(**o.model_dump()) for o in req.options),
    )


def _margin_section(req: RiskLedgerRequest) -> dict[str, Any]:
    items = tuple(CollateralItem(**c.model_dump()) for c in req.collateral)
    normal, stressed = usable_margin(items), stressed_usable_margin(items)
    section: dict[str, Any] = {
        "usable": normal.usable,
        "cash_component": normal.cash_component,
        "non_cash_component": normal.non_cash_component,
        "usable_stressed": stressed.usable,
        "status": "unknown",
    }
    if req.required_margin is None:
        return section
    check = margin_check(req.required_margin, normal.usable, stressed.usable)
    return {
        **section,
        "required": check.required,
        "stressed_required": check.stressed_required,
        "utilisation_stressed": _finite_or_none(check.utilisation_stressed),
        "status": "pass" if check.passes else "fail",
    }


def _warnings(portfolio: Portfolio, margin: dict[str, Any], stress: StressReport, sleeves: dict[str, bool]) -> list[str]:
    warnings: list[str] = []
    if stress.breaches_limit:
        warnings.append(f"stress: worst loss {stress.worst_loss_pct:.1%} of equity in '{stress.worst_scenario}' exceeds limit")
    if margin["status"] == "fail":
        warnings.append("margin: stressed SPAN+ELM exceeds the buffered stressed usable margin")
    if margin["status"] == "unknown":
        warnings.append("margin: required margin not supplied; fetch it from the broker basket-margin API")
    if not sleeves["futures"] and portfolio.futures:
        warnings.append("capital: futures held although one lot exceeds the step limit for this equity")
    return warnings


def build_ledger(req: RiskLedgerRequest) -> dict[str, Any]:
    """Return the full read-only report. Raises ValueError on inconsistent input."""
    portfolio = portfolio_from_request(req)
    rv = risk_vector(portfolio, breadth=req.breadth)
    stress = stress_report(portfolio)
    margin = _margin_section(req)
    sleeves = sleeve_status(req.index_lot_size, req.index_price, req.equity)
    return {
        "risk_vector": {
            "delta": rv.delta,
            "gamma_1pct": rv.gamma_1pct,
            "vega": rv.vega,
            "theta": rv.theta,
            "by_sleeve": rv.by_sleeve,
        },
        "margin": margin,
        "stress": {
            "by_scenario": stress.by_scenario,
            "worst_scenario": stress.worst_scenario,
            "worst_loss": stress.worst_loss,
            "worst_loss_pct": stress.worst_loss_pct,
            "breaches_limit": stress.breaches_limit,
        },
        "sleeves": {**sleeves, "futures_lot_step": futures_lot_step(req.index_lot_size, req.index_price, req.equity)},
        "warnings": _warnings(portfolio, margin, stress, sleeves),
    }

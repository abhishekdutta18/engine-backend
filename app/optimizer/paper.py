"""Paper-mode planning for POST /portfolio/plan: request + live regime -> optimizer -> report.

Nothing here places orders. The regime corridor, breadth and VIX term structure come from the live
regime state unless the request overrides them; a stale regime is used but flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from app.optimizer.candidates import Candidate, Instrument
from app.optimizer.model import OptimizerInputs
from app.optimizer.rounding import IntegerPlan, Plan, plan
from app.optimizer.schemas import CandidateIn, PlanRequest
from app.risk.positions import (
    DeliveryHolding,
    FuturePosition,
    IndexHolding,
    OptionPosition,
)
from app.tax.lots import FyRealised, TaxLedger, TaxLot


@dataclass(frozen=True)
class RegimeContext:
    corridor: tuple[float, float]
    breadth: float
    vts: float | None
    name: str
    source: str  # "live" | "override" | "mixed"
    as_of: str | None = None
    alerts: tuple[str, ...] = ()


def resolve_regime(req: PlanRequest, live: dict[str, Any] | None) -> RegimeContext:
    """Overrides win field by field; anything missing comes from the live state, which must then exist."""
    live_ok = live is not None and live.get("status") in ("ok", "stale")
    if req.needs_regime and not live_ok:
        raise ValueError("live regime state unavailable: pass corridor and breadth explicitly")
    if not live_ok:
        return RegimeContext(req.corridor, req.breadth, req.vts, "override", "override")  # type: ignore[arg-type]
    corridor = req.corridor or tuple(live["regime"]["corridor"])
    breadth = req.breadth if req.breadth is not None else float(live["breadth"]["breadth"])
    vts = req.vts if req.vts is not None else live["term_structure"]["vts"]
    overridden = req.corridor is not None or req.breadth is not None or req.vts is not None
    alerts = ()
    if live["status"] == "stale":
        age = live.get("freshness", {}).get("age_business_days")
        alerts = (f"regime data is stale ({age} business days old): corridor may be out of date",)
    return RegimeContext(corridor, breadth, vts, live["regime"]["name"], "mixed" if overridden else "live",
                         live.get("as_of"), alerts)


def _unit(c: CandidateIn) -> Instrument:
    symbol = c.symbol or c.key
    if c.kind == "index":
        return IndexHolding(symbol, c.price)
    if c.kind == "delivery":
        return DeliveryHolding(symbol, c.price, c.beta, c.beta_down)
    if c.kind == "future":
        return FuturePosition(symbol, 1, c.lot_size, c.price, c.beta, c.beta_down)  # type: ignore[arg-type]
    return OptionPosition(symbol, 1, c.lot_size, c.price, c.strike, c.t_years, c.iv,  # type: ignore[arg-type]
                          c.option_type, c.beta, c.beta_down)


def _candidate(c: CandidateIn) -> Candidate:
    return Candidate(key=c.key, unit=_unit(c), underlying=c.underlying, current_units=c.current_units,
                     cost_rate=c.cost_rate, margin_per_unit=c.margin_per_unit, tax_rate=c.tax_rate,
                     min_units=c.min_units, max_units=c.max_units, max_trade_units=c.max_trade_units)


def to_inputs(req: PlanRequest, regime: RegimeContext, today: date) -> OptimizerInputs:
    cov = pd.DataFrame(req.covariance.matrix, index=req.covariance.symbols, columns=req.covariance.symbols)
    ledger = TaxLedger.from_lots([TaxLot(t.symbol, t.qty, t.cost, t.acquired) for t in req.tax_lots]) \
        if req.tax_lots else None
    return OptimizerInputs(
        equity=req.equity, candidates=tuple(_candidate(c) for c in req.candidates),
        expected_returns=dict(req.expected_returns), cov_daily=cov, corridor=regime.corridor,
        breadth=regime.breadth, vts=regime.vts, regime_confirmed=req.regime_confirmed,
        usable_stressed_margin=req.usable_stressed_margin, stress_loss_max=req.stress_loss_max,
        horizon_days=req.horizon_days, vol_target=req.vol_target, tax_ledger=ledger,
        sale_date=(req.sale_date or today) if ledger else req.sale_date,
        fy_realised=FyRealised(st=req.fy_realised.st, lt=req.fy_realised.lt),
    )


def paper_orders(req: PlanRequest, integer: IntegerPlan) -> list[dict[str, Any]]:
    kinds = {c.key: c.kind for c in req.candidates}
    return [{"key": k, "side": "BUY" if q > 0 else "SELL", "quantity": abs(q),
             "unit": "shares" if kinds[k] in ("index", "delivery") else "lots"}
            for k, q in sorted(integer.orders.items())]


def report(req: PlanRequest, regime: RegimeContext, result: Plan) -> dict[str, Any]:
    cont, integer = result.continuous, result.integer
    ev = integer.evaluation
    return {
        "mode": "paper",
        "regime": {"name": regime.name, "corridor": list(regime.corridor), "breadth": regime.breadth,
                   "vts": regime.vts, "source": regime.source, "as_of": regime.as_of},
        "continuous": {"status": cont.status, "units": cont.units, "trades": cont.trades, "slacks": cont.slacks,
                       "metrics": cont.metrics, "warnings": list(cont.warnings),
                       "disabled_sleeves": list(cont.disabled_sleeves)},
        "integer": {"status": integer.status, "method": integer.method, "protect_mode": integer.protect_mode,
                    "units": integer.units, "metrics": ev.metrics, "slacks": ev.slacks, "violations": ev.violations,
                    "objective": ev.objective,
                    "tax": {"rupees": ev.tax.cost * req.equity, "exact": ev.tax.exact,
                            "rates_unverified": ev.tax.rates_unverified}},
        "orders": paper_orders(req, integer),
        "alerts": [*regime.alerts, *integer.alerts],
    }


def run_paper_plan(req: PlanRequest, live_regime: dict[str, Any] | None, today: date) -> dict[str, Any]:
    """Raises ValueError on inputs the optimizer rejects (mapped to 422 by the route)."""
    regime = resolve_regime(req, live_regime)
    return report(req, regime, plan(to_inputs(req, regime, today)))

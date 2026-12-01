"""The single stress grid used everywhere (spec Section 7, constraint H2).

Options are fully revalued with Black-76 in every scenario: at +/-10% a delta-gamma
approximation misprices short wings badly. Down moves use each name's downside beta, which
also models the correlation-to-one of a crash.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.risk.config import RISK_FREE_RATE, STRESS_LOSS_MAX
from app.risk.positions import Portfolio
from app.risk.pricing import black76

MIN_SHOCKED_PRICE_FRACTION = 0.01  # a shocked underlying never goes below 1% of its price


@dataclass(frozen=True)
class Scenario:
    name: str
    spot: float  # index move, e.g. -0.10
    iv: float  # relative IV change, e.g. +0.50 means IV x 1.5


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("crash", -0.10, 0.50),
    Scenario("sharp_drop", -0.05, 0.30),
    Scenario("drift_down", -0.03, 0.15),
    Scenario("rally", 0.05, -0.20),
    Scenario("melt_up", 0.10, -0.10),
    Scenario("vol_shock_flat", 0.0, 0.40),
)


@dataclass(frozen=True)
class StressReport:
    by_scenario: dict[str, float]  # P&L in rupees (negative = loss)
    worst_scenario: str
    worst_loss: float  # positive rupees
    worst_loss_pct: float  # share of equity
    breaches_limit: bool


def _beta_for(move: float, beta: float, beta_down: float) -> float:
    return beta_down if move < 0.0 else beta


def _shocked(price: float, move: float, beta: float) -> float:
    return max(price * (1.0 + beta * move), price * MIN_SHOCKED_PRICE_FRACTION)


def scenario_pnl(portfolio: Portfolio, scenario: Scenario, rate: float = RISK_FREE_RATE) -> float:
    """Instantaneous P&L of the whole book under one scenario."""
    move = scenario.spot
    pnl = sum(h.value * move for h in portfolio.index)
    pnl += sum(h.value * _beta_for(move, h.beta, h.beta_down) * move for h in portfolio.delivery)
    pnl += sum(f.units * f.price * _beta_for(move, f.beta, f.beta_down) * move for f in portfolio.futures)
    for o in portfolio.options:
        base = black76(o.underlying, o.strike, o.t_years, rate, o.iv, o.option_type).price
        shocked_f = _shocked(o.underlying, move, _beta_for(move, o.beta, o.beta_down))
        shocked_iv = max(o.iv * (1.0 + scenario.iv), 1e-4)
        shocked = black76(shocked_f, o.strike, o.t_years, rate, shocked_iv, o.option_type).price
        pnl += o.units * (shocked - base)
    return float(pnl)


def stress_report(portfolio: Portfolio, loss_limit: float = STRESS_LOSS_MAX) -> StressReport:
    """Run every scenario; flag a breach when the worst loss exceeds `loss_limit` x equity."""
    by_scenario = {s.name: scenario_pnl(portfolio, s) for s in SCENARIOS}
    worst_name = min(by_scenario, key=by_scenario.__getitem__)
    worst_loss = max(0.0, -by_scenario[worst_name])
    worst_pct = worst_loss / portfolio.equity
    return StressReport(
        by_scenario=by_scenario,
        worst_scenario=worst_name,
        worst_loss=worst_loss,
        worst_loss_pct=worst_pct,
        breaches_limit=worst_pct > loss_limit,
    )

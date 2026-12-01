"""Unified risk vector across the four sleeves (spec Section 2).

Every position is expressed in benchmark-index equivalents as a fraction of equity, so the
sleeves add up and beta is never double-counted.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.risk.beta import effective_beta
from app.risk.config import RISK_FREE_RATE
from app.risk.positions import Portfolio
from app.risk.pricing import black76

ONE_PCT = 0.01


@dataclass(frozen=True)
class RiskVector:
    """delta: index-equivalent exposure; gamma_1pct: change in delta per 1% index move;
    vega: P&L per 1 vol point; theta: P&L per day. All are fractions of equity."""

    delta: float
    gamma_1pct: float
    vega: float
    theta: float
    by_sleeve: dict[str, float]


def risk_vector(portfolio: Portfolio, breadth: float, rate: float = RISK_FREE_RATE) -> RiskVector:
    """Compute the risk vector at the given breadth score B_t (drives the effective-beta blend)."""
    equity = portfolio.equity
    index_delta = sum(h.value for h in portfolio.index) / equity
    delivery_delta = sum(h.value * effective_beta(h.beta, h.beta_down, breadth) for h in portfolio.delivery) / equity
    futures_delta = sum(
        f.units * f.price * effective_beta(f.beta, f.beta_down, breadth) for f in portfolio.futures
    ) / equity

    options_delta = gamma = vega = theta = 0.0
    for o in portfolio.options:
        b = effective_beta(o.beta, o.beta_down, breadth)
        v = black76(o.underlying, o.strike, o.t_years, rate, o.iv, o.option_type)
        options_delta += o.units * o.underlying * v.delta * b
        gamma += o.units * v.gamma * o.underlying**2 * b**2
        vega += o.units * v.vega
        theta += o.units * v.theta

    by_sleeve = {
        "index": index_delta,
        "delivery": delivery_delta,
        "futures": futures_delta,
        "options": options_delta / equity,
    }
    return RiskVector(
        delta=sum(by_sleeve.values()),
        gamma_1pct=ONE_PCT * gamma / equity,
        vega=vega / equity,
        theta=theta / equity,
        by_sleeve=by_sleeve,
    )

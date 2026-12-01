"""Tradable candidates and their per-unit sensitivities.

Every sensitivity is computed by running the Phase 1 risk maths on a one-unit book. Delta,
gamma and each stress-scenario P&L (with full option revaluation) are all linear in position
size, so per-unit values times units are exact; in particular the H2 stress constraint is
linear in the decision variables with no delta-gamma approximation, and the optimizer uses the
same single stress grid as the risk ledger.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.optimizer.config import CALENDAR_PER_TRADING_DAY
from app.risk.config import RISK_FREE_RATE
from app.risk.exposure import risk_vector
from app.risk.positions import (
    DeliveryHolding,
    FuturePosition,
    IndexHolding,
    OptionPosition,
    Portfolio,
)
from app.risk.pricing import black76
from app.risk.stress import SCENARIOS, scenario_pnl

Instrument = IndexHolding | DeliveryHolding | FuturePosition | OptionPosition


@dataclass(frozen=True)
class Candidate:
    """One tradable instrument. `unit` is a one-unit template: one share (cash value = price) or
    one lot. Units are shares for cash sleeves and lots for F&O."""

    key: str
    unit: Instrument
    underlying: str  # key into expected_returns and cov_daily
    current_units: float
    cost_rate: float  # all-in trading cost as a share of traded value (premium for options)
    margin_per_unit: float = 0.0  # planner SPAN+ELM per lot, charged on |lots|
    tax_rate: float = 0.0  # delivery only: tax per rupee sold (TaxLedger.marginal_rate)
    min_units: float | None = None  # H4 position limits / OI caps
    max_units: float | None = None
    max_trade_units: float | None = None  # H3 liquidity: cap on |units traded| this session

    def __post_init__(self) -> None:
        if isinstance(self.unit, (FuturePosition, OptionPosition)) and self.unit.lots != 1:
            raise ValueError(f"{self.key}: unit template must be one unit (lots=1), got {self.unit.lots}")
        if isinstance(self.unit, (IndexHolding, DeliveryHolding)) and self.unit.value <= 0:
            raise ValueError(f"{self.key}: unit template must be one unit (value = share price > 0)")
        for name in ("current_units", "cost_rate", "margin_per_unit", "tax_rate"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{self.key}: {name} must be finite")
        if self.cost_rate < 0 or self.margin_per_unit < 0:
            raise ValueError(f"{self.key}: cost_rate and margin_per_unit must be >= 0")
        if self.tax_rate != 0 and not self.is_delivery:
            raise ValueError(f"{self.key}: tax_rate applies to delivery holdings only")
        if self.is_cash and self.current_units < 0:
            raise ValueError(f"{self.key}: cash sleeves cannot be short")

    @property
    def is_cash(self) -> bool:
        return isinstance(self.unit, (IndexHolding, DeliveryHolding))

    @property
    def is_delivery(self) -> bool:
        return isinstance(self.unit, DeliveryHolding)

    @property
    def is_future(self) -> bool:
        return isinstance(self.unit, FuturePosition)


@dataclass(frozen=True)
class UnitSensitivities:
    """Effect of ONE unit, each as a share of equity (stress: P&L per scenario)."""

    beta_delta: float  # index-equivalent delta (Phase 1 risk vector)
    raw_delta: float  # rupee delta to its own underlying / equity (variance and expected return)
    gamma_1pct: float
    stress: dict[str, float]
    trade_value: float  # rupee value of trading one unit / equity (cost base)
    theta_day: float  # per calendar day / equity
    dollar_gamma: float  # 0.5 * gamma * F^2 is the P&L of a unit squared return; this is gamma * F^2 / equity

    def carry(self, daily_var: float, horizon_days: int) -> float:
        """Expected non-directional option P&L over the horizon: theta plus the expected gamma P&L
        under the forecast variance. They cancel when implied vol equals the forecast, so options
        only look attractive when implied and forecast volatility actually differ."""
        theta = self.theta_day * horizon_days * CALENDAR_PER_TRADING_DAY
        return theta + 0.5 * self.dollar_gamma * daily_var * horizon_days


def _one_unit_book(c: Candidate, equity: float) -> Portfolio:
    u = c.unit
    if isinstance(u, IndexHolding):
        return Portfolio(equity, index=(u,))
    if isinstance(u, DeliveryHolding):
        return Portfolio(equity, delivery=(u,))
    if isinstance(u, FuturePosition):
        return Portfolio(equity, futures=(u,))
    return Portfolio(equity, options=(u,))


def unit_sensitivities(c: Candidate, equity: float, breadth: float) -> UnitSensitivities:
    book = _one_unit_book(c, equity)
    rv = risk_vector(book, breadth=breadth)
    stress = {s.name: scenario_pnl(book, s) / equity for s in SCENARIOS}
    u = c.unit
    if isinstance(u, OptionPosition):
        v = black76(u.underlying, u.strike, u.t_years, RISK_FREE_RATE, u.iv, u.option_type)
        return UnitSensitivities(
            beta_delta=rv.delta, raw_delta=v.delta * u.lot_size * u.underlying / equity, gamma_1pct=rv.gamma_1pct,
            stress=stress, trade_value=v.price * u.lot_size / equity, theta_day=v.theta * u.lot_size / equity,
            dollar_gamma=v.gamma * u.underlying**2 * u.lot_size / equity,
        )
    notional = u.lot_size * u.price if isinstance(u, FuturePosition) else u.value
    return UnitSensitivities(beta_delta=rv.delta, raw_delta=notional / equity, gamma_1pct=0.0, stress=stress,
                             trade_value=notional / equity, theta_day=0.0, dollar_gamma=0.0)

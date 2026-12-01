"""Usable margin under the 50% cash-component rule, normal and stressed (spec Section 3.1, H1).

Haircuts apply to both legs. Unsettled proceeds and in-process pledges count as zero.
Non-cash collateral can only cover as much margin as the cash component does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from app.risk.config import ALPHA_BUF, COLLATERAL_STRESS_SHOCK, HAIRCUT_STRESS_PP, SPAN_STRESS_MULT


@dataclass(frozen=True)
class CollateralItem:
    """One collateral line. `beta_down` scales the stress price shock (0 for cash/liquid funds)."""

    value: float
    haircut: float
    is_cash_equivalent: bool
    settled: bool = True
    beta_down: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.value) and self.value >= 0.0):
            raise ValueError("collateral value must be finite and >= 0")
        if not (0.0 <= self.haircut <= 1.0):
            raise ValueError(f"haircut must be in [0, 1], got {self.haircut}")
        if not (math.isfinite(self.beta_down) and self.beta_down >= 0.0):
            raise ValueError("beta_down must be finite and >= 0")

    @property
    def margin_value(self) -> float:
        return self.value * (1.0 - self.haircut) if self.settled else 0.0


@dataclass(frozen=True)
class UsableMargin:
    cash_component: float
    non_cash_component: float

    @property
    def usable(self) -> float:
        return self.cash_component + min(self.cash_component, self.non_cash_component)


@dataclass(frozen=True)
class MarginCheck:
    required: float
    stressed_required: float
    usable: float
    usable_stressed: float
    utilisation_stressed: float
    passes: bool


def usable_margin(items: tuple[CollateralItem, ...]) -> UsableMargin:
    """C + min(C, N) with haircuts on both cash-equivalents and non-cash collateral."""
    cash = sum(i.margin_value for i in items if i.is_cash_equivalent)
    non_cash = sum(i.margin_value for i in items if not i.is_cash_equivalent)
    return UsableMargin(cash_component=cash, non_cash_component=non_cash)


def _stress_item(item: CollateralItem) -> CollateralItem:
    shocked_value = max(0.0, item.value * (1.0 + COLLATERAL_STRESS_SHOCK * item.beta_down))
    return replace(item, value=shocked_value, haircut=min(1.0, item.haircut + HAIRCUT_STRESS_PP))


def stressed_usable_margin(items: tuple[CollateralItem, ...]) -> UsableMargin:
    """Usable margin after a -10% x beta_down price shock and haircuts +10 percentage points."""
    return usable_margin(tuple(_stress_item(i) for i in items))


def margin_check(required: float, usable: float, usable_stressed: float, alpha_buf: float = ALPHA_BUF) -> MarginCheck:
    """H1: SPAN+ELM x 1.5 must fit inside alpha_buf x stressed usable margin."""
    if not (math.isfinite(required) and required >= 0.0):
        raise ValueError("required margin must be finite and >= 0")
    stressed_required = required * SPAN_STRESS_MULT
    capacity = alpha_buf * usable_stressed
    utilisation = stressed_required / usable_stressed if usable_stressed > 0 else math.inf
    return MarginCheck(
        required=required,
        stressed_required=stressed_required,
        usable=usable,
        usable_stressed=usable_stressed,
        utilisation_stressed=utilisation,
        passes=stressed_required <= capacity,
    )

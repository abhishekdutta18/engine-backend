"""Immutable position types for the four sleeves. Each validates itself at construction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.risk.pricing import is_call


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


@dataclass(frozen=True)
class IndexHolding:
    """Index ETF / index fund held in cash. Beta is 1 by definition."""

    symbol: str
    value: float

    def __post_init__(self) -> None:
        _require(_finite(self.value) and self.value >= 0.0, f"{self.symbol}: value must be finite and >= 0")


@dataclass(frozen=True)
class DeliveryHolding:
    """Cash equity held in delivery, valued at market."""

    symbol: str
    value: float
    beta: float
    beta_down: float

    def __post_init__(self) -> None:
        _require(_finite(self.value, self.beta, self.beta_down), f"{self.symbol}: non-finite input")
        _require(self.value >= 0.0, f"{self.symbol}: value must be >= 0 (no short delivery)")


@dataclass(frozen=True)
class FuturePosition:
    """Futures position; `lots` is signed (negative = short)."""

    symbol: str
    lots: int
    lot_size: int
    price: float
    beta: float = 1.0
    beta_down: float = 1.0

    def __post_init__(self) -> None:
        _require(self.lot_size > 0, f"{self.symbol}: lot_size must be positive")
        _require(_finite(self.price, self.beta, self.beta_down) and self.price > 0.0, f"{self.symbol}: bad price/beta")

    @property
    def units(self) -> int:
        return self.lots * self.lot_size


@dataclass(frozen=True)
class OptionPosition:
    """European option position priced with Black-76 on `underlying` (futures/forward price)."""

    symbol: str
    lots: int
    lot_size: int
    underlying: float
    strike: float
    t_years: float
    iv: float
    option_type: str
    beta: float = 1.0
    beta_down: float = 1.0

    def __post_init__(self) -> None:
        _require(self.lot_size > 0, f"{self.symbol}: lot_size must be positive")
        _require(_finite(self.underlying, self.strike, self.t_years, self.iv, self.beta, self.beta_down),
                 f"{self.symbol}: non-finite input")
        _require(self.underlying > 0.0 and self.strike > 0.0, f"{self.symbol}: underlying and strike must be > 0")
        _require(self.t_years > 0.0 and self.iv > 0.0, f"{self.symbol}: t_years and iv must be > 0")
        is_call(self.option_type)  # raises on an unknown type

    @property
    def units(self) -> int:
        return self.lots * self.lot_size


@dataclass(frozen=True)
class Portfolio:
    """All four sleeves plus total equity E_t, the denominator for every exposure."""

    equity: float
    index: tuple[IndexHolding, ...] = field(default_factory=tuple)
    delivery: tuple[DeliveryHolding, ...] = field(default_factory=tuple)
    futures: tuple[FuturePosition, ...] = field(default_factory=tuple)
    options: tuple[OptionPosition, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require(_finite(self.equity) and self.equity > 0.0, "equity must be finite and > 0")

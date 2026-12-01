"""Request schema for POST /risk/ledger. Field limits reject bad input before any maths runs."""

from __future__ import annotations

from pydantic import BaseModel, Field

MAX_POSITIONS = 500


class IndexIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    value: float = Field(ge=0)


class DeliveryIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    value: float = Field(ge=0)
    beta: float = Field(default=1.0, ge=-5, le=5)
    beta_down: float = Field(default=1.0, ge=-5, le=5)


class FutureIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    lots: int = Field(ge=-10_000, le=10_000)
    lot_size: int = Field(gt=0)
    price: float = Field(gt=0)
    beta: float = Field(default=1.0, ge=-5, le=5)
    beta_down: float = Field(default=1.0, ge=-5, le=5)


class OptionIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    lots: int = Field(ge=-10_000, le=10_000)
    lot_size: int = Field(gt=0)
    underlying: float = Field(gt=0, description="futures/forward price of the underlying")
    strike: float = Field(gt=0)
    t_years: float = Field(gt=0, le=5)
    iv: float = Field(gt=0, le=5, description="annualised implied vol as a decimal, e.g. 0.15")
    option_type: str = Field(pattern="^(CE|PE)$")
    beta: float = Field(default=1.0, ge=-5, le=5)
    beta_down: float = Field(default=1.0, ge=-5, le=5)


class CollateralIn(BaseModel):
    value: float = Field(ge=0)
    haircut: float = Field(ge=0, le=1)
    is_cash_equivalent: bool
    settled: bool = True
    beta_down: float = Field(default=1.0, ge=0, le=5)


class RiskLedgerRequest(BaseModel):
    equity: float = Field(gt=0)
    breadth: float = Field(default=0.0, ge=-1, le=1, description="composite breadth score B_t")
    required_margin: float | None = Field(default=None, ge=0, description="SPAN + ELM from the broker; null if unknown")
    index: list[IndexIn] = Field(default_factory=list, max_length=MAX_POSITIONS)
    delivery: list[DeliveryIn] = Field(default_factory=list, max_length=MAX_POSITIONS)
    futures: list[FutureIn] = Field(default_factory=list, max_length=MAX_POSITIONS)
    options: list[OptionIn] = Field(default_factory=list, max_length=MAX_POSITIONS)
    collateral: list[CollateralIn] = Field(default_factory=list, max_length=MAX_POSITIONS)
    index_lot_size: int = Field(gt=0, description="benchmark index futures lot size")
    index_price: float = Field(gt=0, description="benchmark index futures price")

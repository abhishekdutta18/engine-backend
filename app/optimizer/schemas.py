"""Request schema for POST /portfolio/plan (paper mode). Field limits reject bad input before any maths."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.optimizer import config as oc
from app.regime.config import STRESS_POLICIES
from app.risk.config import STRESS_LOSS_MAX

MAX_CANDIDATES = 200
MAX_TAX_LOTS = 5_000


class CandidateIn(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    kind: Literal["index", "delivery", "future", "option"]
    underlying: str = Field(min_length=1, max_length=64, description="key into expected_returns / covariance")
    symbol: str | None = Field(default=None, max_length=64, description="tax-ledger symbol; defaults to key")
    price: float = Field(gt=0, description="share price; futures price; option underlying forward")
    lot_size: int | None = Field(default=None, gt=0)
    beta: float = Field(default=1.0, ge=-5, le=5)
    beta_down: float = Field(default=1.0, ge=-5, le=5)
    strike: float | None = Field(default=None, gt=0)
    t_years: float | None = Field(default=None, gt=0, le=5)
    iv: float | None = Field(default=None, gt=0, le=5)
    option_type: Literal["CE", "PE"] | None = None
    current_units: float = Field(default=0.0, ge=-1e9, le=1e9, description="shares (cash) or lots (F&O)")
    cost_rate: float = Field(ge=0, le=0.05)
    margin_per_unit: float = Field(default=0.0, ge=0)
    tax_rate: float = Field(default=0.0, ge=-1, le=1, description="delivery only; linear rate for the convex solve")
    min_units: float | None = None
    max_units: float | None = None
    max_trade_units: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _fields_for_kind(self) -> CandidateIn:
        if self.kind in ("future", "option") and self.lot_size is None:
            raise ValueError(f"{self.key}: lot_size is required for {self.kind}")
        if self.kind == "option" and None in (self.strike, self.t_years, self.iv, self.option_type):
            raise ValueError(f"{self.key}: options need strike, t_years, iv and option_type")
        return self


class CovarianceIn(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=MAX_CANDIDATES)
    matrix: list[list[float]] = Field(description="daily return covariance, rows/cols in `symbols` order")

    @model_validator(mode="after")
    def _square(self) -> CovarianceIn:
        n = len(self.symbols)
        if len(set(self.symbols)) != n:
            raise ValueError("covariance symbols must be unique")
        if len(self.matrix) != n or any(len(row) != n for row in self.matrix):
            raise ValueError(f"covariance matrix must be {n}x{n}")
        return self


class TaxLotIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    qty: int = Field(gt=0)
    cost: float = Field(ge=0)
    acquired: date


class FyRealisedIn(BaseModel):
    st: float = 0.0
    lt: float = 0.0


class PlanRequest(BaseModel):
    equity: float = Field(gt=0)
    candidates: list[CandidateIn] = Field(min_length=1, max_length=MAX_CANDIDATES)
    expected_returns: dict[str, float] = Field(description="per underlying, over horizon_days")
    covariance: CovarianceIn
    usable_stressed_margin: float | None = Field(default=None, gt=0, description="rupees, after stressed haircuts")
    regime_confirmed: bool = False
    stress_loss_max: float = Field(default=STRESS_LOSS_MAX, gt=0, le=1)
    horizon_days: int = Field(default=oc.DEFAULT_HORIZON_DAYS, ge=1, le=252)
    vol_target: float = Field(default=oc.VOL_TARGET, gt=0, le=2)
    # Live regime state is used unless overridden
    corridor: tuple[float, float] | None = None
    breadth: float | None = Field(default=None, ge=-1, le=1)
    vts: float | None = Field(default=None, ge=-5, le=5)
    stress_policy: str | None = None
    # Exact FIFO tax at the integer stage
    tax_lots: list[TaxLotIn] = Field(default_factory=list, max_length=MAX_TAX_LOTS)
    sale_date: date | None = None
    fy_realised: FyRealisedIn = FyRealisedIn()

    @model_validator(mode="after")
    def _check(self) -> PlanRequest:
        if self.stress_policy is not None and self.stress_policy not in STRESS_POLICIES:
            raise ValueError(f"stress_policy must be one of {sorted(STRESS_POLICIES)}")
        if self.corridor is not None and self.corridor[0] > self.corridor[1]:
            raise ValueError("corridor lower bound exceeds upper bound")
        return self

    @property
    def needs_regime(self) -> bool:
        return self.corridor is None or self.breadth is None

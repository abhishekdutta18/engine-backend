"""Inputs and the numeric problem data shared by the continuous solve and the integer stage.

One builder produces every coefficient (sensitivities, bounds, limits, penalties' inputs), so
the cvxpy solve (problem.py) and the integer-point evaluation (evaluate.py) cannot drift apart.

Positions are scaled: x_j = units_j * scale_j, where scale_j is one unit's traded value or
delta as a share of equity, so coefficients are O(1) for the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from app.optimizer import config as oc
from app.optimizer.candidates import Candidate, UnitSensitivities, unit_sensitivities
from app.risk.capital import futures_lot_step
from app.risk.config import ALPHA_BUF, FUT_STEP_MAX, SPAN_STRESS_MULT, STRESS_LOSS_MAX
from app.risk.stress import SCENARIOS
from app.tax.lots import FyRealised, TaxLedger

MIN_SCALE = 1e-12


@dataclass(frozen=True)
class OptimizerInputs:
    equity: float
    candidates: tuple[Candidate, ...]
    expected_returns: dict[str, float]  # per underlying, over `horizon_days`
    cov_daily: pd.DataFrame  # daily return covariance of underlyings (e.g. Ledoit-Wolf)
    corridor: tuple[float, float]  # regime delta corridor
    breadth: float
    vts: float | None
    regime_confirmed: bool = False  # lifts the H5 delivery sell budget
    usable_stressed_margin: float | None = None  # rupees; required when any candidate carries margin
    stress_loss_max: float = STRESS_LOSS_MAX
    horizon_days: int = oc.DEFAULT_HORIZON_DAYS
    vol_target: float = oc.VOL_TARGET
    # Exact FIFO tax at the integer stage (spec 6 step 4). Without a ledger, the linear tax_rate is used.
    tax_ledger: TaxLedger | None = None
    sale_date: date | None = None
    fy_realised: FyRealised = field(default_factory=FyRealised)


def validate(inp: OptimizerInputs) -> None:
    if not inp.candidates:
        raise ValueError("no candidates")
    keys = [c.key for c in inp.candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("candidate keys must be unique")
    if inp.equity <= 0 or inp.horizon_days < 1:
        raise ValueError("equity must be > 0 and horizon_days >= 1")
    if inp.corridor[0] > inp.corridor[1]:
        raise ValueError("corridor lower bound exceeds upper bound")
    for c in inp.candidates:
        if c.underlying not in inp.cov_daily.index:
            raise ValueError(f"{c.key}: underlying {c.underlying!r} missing from cov_daily")
        if c.underlying not in inp.expected_returns:
            raise ValueError(f"{c.key}: underlying {c.underlying!r} missing from expected_returns")
    if any(c.margin_per_unit > 0 for c in inp.candidates) and not inp.usable_stressed_margin:
        raise ValueError("derivative candidates carry margin: usable_stressed_margin is required")
    if inp.tax_ledger is not None:
        if inp.sale_date is None:
            raise ValueError("sale_date is required with a tax_ledger")
        for c in inp.candidates:
            if c.is_delivery and inp.tax_ledger.quantity(c.unit.symbol) != round(c.current_units):
                raise ValueError(f"{c.key}: tax ledger holds {inp.tax_ledger.quantity(c.unit.symbol)} shares, "
                                 f"candidate says {c.current_units}")


@dataclass(frozen=True)
class ProblemData:
    """Every coefficient of the Section 5 problem, per SCALED unit, as numpy arrays."""

    inputs: OptimizerInputs
    sens: tuple[UnitSensitivities, ...]
    scale: np.ndarray
    current: np.ndarray  # scaled current positions
    underlyings: tuple[str, ...]
    exposure: np.ndarray  # underlyings x candidates: raw delta per scaled unit
    factor: np.ndarray  # daily return std components: cov_daily = factor-space L L^T
    mu: np.ndarray  # expected return per underlying
    carry: np.ndarray
    beta_delta: np.ndarray
    gamma: np.ndarray
    cost: np.ndarray  # trading cost per scaled unit traded
    stress: np.ndarray  # scenarios x candidates: P&L share of equity per scaled unit
    margin: np.ndarray  # planner margin share of equity per scaled unit (charged on |x|)
    lower: np.ndarray  # scaled bounds (may be -inf / inf)
    upper: np.ndarray
    trade_cap: np.ndarray  # scaled |trade| cap (inf when none)
    delivery: tuple[int, ...]
    tax_linear: np.ndarray  # per delivery candidate, raw marginal rate (may be negative)
    sell_budget: float  # H5, scaled; inf once the regime is confirmed
    margin_limit: float  # H1 right-hand side, share of equity (inf when no margin)
    gamma_floor: float
    disabled: tuple[str, ...]

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(c.key for c in self.inputs.candidates)


def _cov_root(cov: pd.DataFrame) -> np.ndarray:
    """L with cov = L L^T; negative eigenvalues from estimation noise are clipped to zero."""
    arr = cov.to_numpy(float)
    values, vectors = np.linalg.eigh((arr + arr.T) / 2)
    return vectors * np.sqrt(np.clip(values, 0.0, None))


def _bounds(inp: OptimizerInputs, scale: np.ndarray, current: np.ndarray, disabled: tuple[str, ...]):
    lower, upper = np.full(len(scale), -np.inf), np.full(len(scale), np.inf)
    for j, c in enumerate(inp.candidates):
        if c.is_cash:
            lower[j] = 0.0
        if c.min_units is not None:
            lower[j] = max(lower[j], c.min_units * scale[j])
        if c.max_units is not None:
            upper[j] = min(upper[j], c.max_units * scale[j])
        if c.is_future and "futures" in disabled:  # capital floor: may only reduce toward zero
            lower[j], upper[j] = max(lower[j], min(0.0, current[j])), min(upper[j], max(0.0, current[j]))
    return lower, upper


def build(inp: OptimizerInputs) -> ProblemData:
    """Validate the inputs and compute every coefficient once."""
    validate(inp)
    cands = inp.candidates
    sens = tuple(unit_sensitivities(c, inp.equity, inp.breadth) for c in cands)
    scale = np.array([max(abs(s.trade_value), abs(s.raw_delta), MIN_SCALE) for s in sens])
    current = np.array([c.current_units for c in cands]) * scale
    underlyings = tuple(inp.cov_daily.index)
    exposure = np.zeros((len(underlyings), len(cands)))
    for j, (c, s) in enumerate(zip(cands, sens)):
        exposure[underlyings.index(c.underlying), j] = s.raw_delta / scale[j]
    cov = inp.cov_daily.loc[list(underlyings), list(underlyings)]
    var_daily = np.diag(cov.to_numpy(float))
    disabled = tuple(sorted({"futures" for c in cands if c.is_future
                             and futures_lot_step(c.unit.lot_size, c.unit.price, inp.equity) > FUT_STEP_MAX}))
    lower, upper = _bounds(inp, scale, current, disabled)
    delivery = tuple(j for j, c in enumerate(cands) if c.is_delivery)
    margin = np.array([c.margin_per_unit / inp.equity for c in cands]) / scale
    return ProblemData(
        inputs=inp, sens=sens, scale=scale, current=current, underlyings=underlyings, exposure=exposure,
        factor=_cov_root(cov).T @ exposure,
        mu=np.array([inp.expected_returns[u] for u in underlyings]),
        carry=np.array([s.carry(var_daily[underlyings.index(c.underlying)], inp.horizon_days)
                        for c, s in zip(cands, sens)]) / scale,
        beta_delta=np.array([s.beta_delta for s in sens]) / scale,
        gamma=np.array([s.gamma_1pct for s in sens]) / scale,
        cost=np.array([c.cost_rate * s.trade_value for c, s in zip(cands, sens)]) / scale,
        stress=np.array([[s.stress[sc.name] for s in sens] for sc in SCENARIOS]) / scale,
        margin=margin,
        lower=lower, upper=upper,
        trade_cap=np.array([np.inf if c.max_trade_units is None else c.max_trade_units for c in cands]) * scale,
        delivery=delivery,
        tax_linear=np.array([cands[j].tax_rate for j in delivery]),
        sell_budget=np.inf if inp.regime_confirmed else oc.DELIVERY_SELL_BUDGET * float(current[list(delivery)].sum()),
        margin_limit=(ALPHA_BUF * inp.usable_stressed_margin / inp.equity / SPAN_STRESS_MULT) if margin.any() else np.inf,
        gamma_floor=oc.GAMMA_FLOOR_CONTANGO if inp.vts is not None and inp.vts >= 0 else oc.GAMMA_FLOOR_BACKWARDATION,
        disabled=disabled,
    )

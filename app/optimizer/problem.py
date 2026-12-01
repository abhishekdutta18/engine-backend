"""Continuous solve of the spec Section 5 problem with cvxpy (Clarabel).

Decision variables are scaled positions x_j = units_j * scale_j, where scale_j is one unit's
traded value or delta as a share of equity, so every coefficient is O(1) for the solver.

Hard (never relaxed): H1 stressed margin, H2 stress loss on the single grid, H3 trade caps,
H4 position bounds, H5 delivery sell budget, plus no short cash and the capital floor.
Soft (slack + penalty, vol > delta > convexity): S1 delta corridor, S2 vol target, S3 gamma floor.
Infeasible hard limits return status "infeasible"; the rounding stage (3c) owns de-risking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd

from app.optimizer import config as oc
from app.optimizer.candidates import Candidate, UnitSensitivities, unit_sensitivities
from app.risk.capital import futures_lot_step
from app.risk.config import ALPHA_BUF, FUT_STEP_MAX, SPAN_STRESS_MULT, STRESS_LOSS_MAX
from app.risk.stress import SCENARIOS

log = logging.getLogger(__name__)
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


@dataclass(frozen=True)
class OptimizationResult:
    status: str
    units: dict[str, float] = field(default_factory=dict)  # continuous shares / lots
    trades: dict[str, float] = field(default_factory=dict)
    slacks: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    disabled_sleeves: tuple[str, ...] = ()


def _validate(inp: OptimizerInputs) -> None:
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


def _cov_root(cov: pd.DataFrame) -> np.ndarray:
    """L with cov = L L^T; negative eigenvalues from estimation noise are clipped to zero."""
    values, vectors = np.linalg.eigh((cov.to_numpy(float) + cov.to_numpy(float).T) / 2)
    return vectors * np.sqrt(np.clip(values, 0.0, None))


@dataclass(frozen=True)
class _Model:
    sens: list[UnitSensitivities]
    scale: np.ndarray
    current: np.ndarray  # scaled
    underlyings: list[str]
    exposure: np.ndarray  # underlyings x candidates, per scaled unit
    disabled: tuple[str, ...]


def _model(inp: OptimizerInputs) -> _Model:
    sens = [unit_sensitivities(c, inp.equity, inp.breadth) for c in inp.candidates]
    scale = np.array([max(abs(s.trade_value), abs(s.raw_delta), MIN_SCALE) for s in sens])
    underlyings = list(inp.cov_daily.index)
    exposure = np.zeros((len(underlyings), len(sens)))
    for j, (c, s) in enumerate(zip(inp.candidates, sens)):
        exposure[underlyings.index(c.underlying), j] = s.raw_delta / scale[j]
    disabled = tuple(sorted({"futures" for c in inp.candidates if c.is_future and futures_lot_step(
        c.unit.lot_size, c.unit.price, inp.equity) > FUT_STEP_MAX}))
    current = np.array([c.current_units for c in inp.candidates]) * scale
    return _Model(sens, scale, current, underlyings, exposure, disabled)


def _hard_constraints(inp: OptimizerInputs, m: _Model, x: cp.Variable, sell: cp.Variable) -> list[Any]:
    cons: list[Any] = []
    for j, c in enumerate(inp.candidates):
        lo = 0.0 if c.is_cash else -np.inf
        hi = np.inf
        if c.min_units is not None:
            lo = max(lo, c.min_units * m.scale[j])
        if c.max_units is not None:
            hi = min(hi, c.max_units * m.scale[j])
        if c.is_future and "futures" in m.disabled:  # capital floor: may only reduce toward zero
            lo, hi = max(lo, min(0.0, m.current[j])), min(hi, max(0.0, m.current[j]))
        if np.isfinite(lo):
            cons.append(x[j] >= lo)
        if np.isfinite(hi):
            cons.append(x[j] <= hi)
        if c.max_trade_units is not None:
            cons.append(cp.abs(x[j] - m.current[j]) <= c.max_trade_units * m.scale[j])
    for sc in SCENARIOS:  # H2: exact, every scenario P&L is linear in units
        cons.append(np.array([s.stress[sc.name] / k for s, k in zip(m.sens, m.scale)]) @ x >= -inp.stress_loss_max)
    margin = np.array([c.margin_per_unit / inp.equity / k for c, k in zip(inp.candidates, m.scale)])
    if margin.any():  # H1
        cons.append(SPAN_STRESS_MULT * margin @ cp.abs(x) <= ALPHA_BUF * inp.usable_stressed_margin / inp.equity)
    d_idx = [j for j, c in enumerate(inp.candidates) if c.is_delivery]
    if d_idx:
        cons.append(sell >= m.current[d_idx] - x[d_idx])
        if not inp.regime_confirmed:  # H5
            cons.append(cp.sum(sell) <= oc.DELIVERY_SELL_BUDGET * float(m.current[d_idx].sum()))
    return cons


def _gamma_floor(vts: float | None) -> float:
    return oc.GAMMA_FLOOR_CONTANGO if vts is not None and vts >= 0 else oc.GAMMA_FLOOR_BACKWARDATION


def optimize(inp: OptimizerInputs) -> OptimizationResult:
    """Solve the continuous problem. Raises ValueError on malformed input; never trades."""
    _validate(inp)
    m = _model(inp)
    n, d_idx = len(inp.candidates), [j for j, c in enumerate(inp.candidates) if c.is_delivery]
    x, sell = cp.Variable(n), cp.Variable(max(len(d_idx), 1), nonneg=True)
    s_delta, s_vol, s_gamma = cp.Variable(nonneg=True), cp.Variable(nonneg=True), cp.Variable(nonneg=True)

    root = _cov_root(inp.cov_daily.loc[m.underlyings, m.underlyings])
    factor = root.T @ m.exposure  # daily return std components per scaled unit
    var_daily = np.diag(inp.cov_daily.loc[m.underlyings, m.underlyings].to_numpy(float))
    mu = np.array([inp.expected_returns[u] for u in m.underlyings])
    carry = np.array([s.carry(var_daily[m.underlyings.index(c.underlying)], inp.horizon_days) / k
                      for c, s, k in zip(inp.candidates, m.sens, m.scale)])
    beta_delta = np.array([s.beta_delta / k for s, k in zip(m.sens, m.scale)])
    gamma = np.array([s.gamma_1pct / k for s, k in zip(m.sens, m.scale)])
    cost = np.array([c.cost_rate * s.trade_value / k for c, s, k in zip(inp.candidates, m.sens, m.scale)])
    tax = np.array([max(inp.candidates[j].tax_rate, 0.0) for j in d_idx]) if d_idx else np.zeros(1)

    expected = mu @ (m.exposure @ x) + carry @ x
    variance = inp.horizon_days * cp.sum_squares(factor @ x)
    vol_annual = np.sqrt(oc.TRADING_DAYS_PER_YEAR) * cp.norm(factor @ x, 2)
    soft = [beta_delta @ x >= inp.corridor[0] - s_delta, beta_delta @ x <= inp.corridor[1] + s_delta,
            vol_annual <= inp.vol_target + s_vol, gamma @ x >= _gamma_floor(inp.vts) - s_gamma]
    objective = (expected - 0.5 * oc.RISK_AVERSION * variance - cost @ cp.abs(x - m.current)
                 - (tax @ sell if d_idx else 0)
                 - oc.PENALTY_VOL * s_vol - oc.PENALTY_DELTA * s_delta - oc.PENALTY_CONVEXITY * s_gamma)
    problem = cp.Problem(cp.Maximize(objective), _hard_constraints(inp, m, x, sell) + soft)
    problem.solve(solver=cp.CLARABEL)

    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return OptimizationResult(status="infeasible", disabled_sleeves=m.disabled,
                                  warnings=("hard limits (H1-H5) cannot all be met: de-risk required",))
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return OptimizationResult(status=f"solver_error:{problem.status}", disabled_sleeves=m.disabled)
    return _result(inp, m, x.value, {"delta": s_delta.value, "vol": s_vol.value, "convexity": s_gamma.value},
                   factor, beta_delta, gamma, problem.status, d_idx)


def _result(inp: OptimizerInputs, m: _Model, xv: np.ndarray, slacks: dict[str, Any], factor: np.ndarray,
            beta_delta: np.ndarray, gamma: np.ndarray, status: str, d_idx: list[int]) -> OptimizationResult:
    units = {c.key: float(xv[j] / m.scale[j]) for j, c in enumerate(inp.candidates)}
    stress = {sc.name: float(sum(s.stress[sc.name] / k * v for s, k, v in zip(m.sens, m.scale, xv)))
              for sc in SCENARIOS}
    sold = float(np.clip(m.current[d_idx] - xv[d_idx], 0.0, None).sum()) if d_idx else 0.0
    metrics = {
        "delta": float(beta_delta @ xv),
        "gamma_1pct": float(gamma @ xv),
        "vol_annual": float(np.sqrt(oc.TRADING_DAYS_PER_YEAR) * np.linalg.norm(factor @ xv)),
        "worst_stress_loss": max(0.0, -min(stress.values())),
        "delivery_sold": sold,
    }
    slack_values = {k: max(float(v or 0.0), 0.0) for k, v in slacks.items()}
    warnings = [f"soft target '{k}' missed by {v:.4f} (slack)" for k, v in slack_values.items() if v > oc.SLACK_ALERT]
    if status == cp.OPTIMAL_INACCURATE:
        warnings.append("solver reported optimal_inaccurate")
    if any(c.is_delivery and c.tax_rate < 0 for c in inp.candidates):
        warnings.append("negative marginal tax (loss lots) clamped to 0 in the convex solve; rounding prices it exactly")
    for w in warnings:
        log.warning("optimizer: %s", w)
    return OptimizationResult(
        status="optimal", units=units,
        trades={c.key: units[c.key] - c.current_units for c in inp.candidates},
        slacks=slack_values, metrics=metrics, warnings=tuple(warnings), disabled_sleeves=m.disabled,
    )

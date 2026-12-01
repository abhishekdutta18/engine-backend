"""Continuous solve of the spec Section 5 problem with cvxpy (Clarabel).

Hard (never relaxed): H1 stressed margin, H2 stress loss on the single grid, H3 trade caps,
H4 position bounds, H5 delivery sell budget, plus no short cash and the capital floor.
Soft (slack + penalty, vol > delta > convexity): S1 delta corridor, S2 vol target, S3 gamma floor.
Infeasible hard limits return status "infeasible"; the integer stage (rounding.py) de-risks.
All coefficients come from model.build, shared with the integer-point evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np

from app.optimizer import config as oc
from app.optimizer.model import OptimizerInputs, ProblemData, build

__all__ = ["OptimizationResult", "OptimizerInputs", "continuous_result", "optimize", "solve_continuous"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OptimizationResult:
    status: str
    units: dict[str, float] = field(default_factory=dict)  # continuous shares / lots
    trades: dict[str, float] = field(default_factory=dict)
    slacks: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    disabled_sleeves: tuple[str, ...] = ()


def _hard_constraints(d: ProblemData, x: cp.Variable, sell: cp.Variable) -> list[Any]:
    cons: list[Any] = []
    finite_lo, finite_hi = np.isfinite(d.lower), np.isfinite(d.upper)
    if finite_lo.any():
        cons.append(x[finite_lo] >= d.lower[finite_lo])
    if finite_hi.any():
        cons.append(x[finite_hi] <= d.upper[finite_hi])
    capped = np.isfinite(d.trade_cap)
    if capped.any():
        cons.append(cp.abs(x[capped] - d.current[capped]) <= d.trade_cap[capped])
    cons.append(d.stress @ x >= -d.inputs.stress_loss_max)  # H2, one row per scenario
    if np.isfinite(d.margin_limit):  # H1
        cons.append(d.margin @ cp.abs(x) <= d.margin_limit)
    if d.delivery:
        idx = list(d.delivery)
        cons.append(sell >= d.current[idx] - x[idx])
        if np.isfinite(d.sell_budget):  # H5
            cons.append(cp.sum(sell) <= d.sell_budget)
    return cons


def solve_continuous(d: ProblemData) -> tuple[str, np.ndarray | None, dict[str, float]]:
    """Solve; returns (cvxpy status, scaled x or None, slack values)."""
    inp, n = d.inputs, len(d.scale)
    x, sell = cp.Variable(n), cp.Variable(max(len(d.delivery), 1), nonneg=True)
    s_delta, s_vol, s_gamma = cp.Variable(nonneg=True), cp.Variable(nonneg=True), cp.Variable(nonneg=True)
    expected = d.mu @ (d.exposure @ x) + d.carry @ x
    variance = inp.horizon_days * cp.sum_squares(d.factor @ x)
    vol_annual = np.sqrt(oc.TRADING_DAYS_PER_YEAR) * cp.norm(d.factor @ x, 2)
    soft = [d.beta_delta @ x >= inp.corridor[0] - s_delta, d.beta_delta @ x <= inp.corridor[1] + s_delta,
            vol_annual <= inp.vol_target + s_vol, d.gamma @ x >= d.gamma_floor - s_gamma]
    # Negative marginal tax (loss lots) would reward phantom sells and break convexity: clamp here,
    # the integer stage prices sales exactly.
    tax = np.clip(d.tax_linear, 0.0, None) @ sell if d.delivery else 0
    objective = (expected - 0.5 * oc.RISK_AVERSION * variance - d.cost @ cp.abs(x - d.current) - tax
                 - oc.PENALTY_VOL * s_vol - oc.PENALTY_DELTA * s_delta - oc.PENALTY_CONVEXITY * s_gamma)
    problem = cp.Problem(cp.Maximize(objective), _hard_constraints(d, x, sell) + soft)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return problem.status, None, {}
    slacks = {"delta": s_delta.value, "vol": s_vol.value, "convexity": s_gamma.value}
    return problem.status, x.value, {k: max(float(v or 0.0), 0.0) for k, v in slacks.items()}


def continuous_result(d: ProblemData) -> tuple[OptimizationResult, np.ndarray | None]:
    """Solve and report the continuous optimum; also returns the scaled solution (None if no optimum)."""
    from app.optimizer.evaluate import evaluate

    status, xv, slacks = solve_continuous(d)
    if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return OptimizationResult(status="infeasible", disabled_sleeves=d.disabled,
                                  warnings=("hard limits (H1-H5) cannot all be met: de-risk required",)), None
    if xv is None:
        return OptimizationResult(status=f"solver_error:{status}", disabled_sleeves=d.disabled), None
    ev = evaluate(d, xv, exact_tax=False)
    warnings = [f"soft target '{k}' missed by {v:.4f} (slack)" for k, v in slacks.items() if v > oc.SLACK_ALERT]
    if status == cp.OPTIMAL_INACCURATE:
        warnings.append("solver reported optimal_inaccurate")
    if (d.tax_linear < 0).any():
        warnings.append("negative marginal tax (loss lots) clamped to 0 in the convex solve; rounding prices it exactly")
    for w in warnings:
        log.warning("optimizer: %s", w)
    units = ev.units_dict(d)
    result = OptimizationResult(
        status="optimal", units=units,
        trades={c.key: units[c.key] - c.current_units for c in d.inputs.candidates},
        slacks=slacks, metrics=ev.metrics, warnings=tuple(warnings), disabled_sleeves=d.disabled,
    )
    return result, xv


def optimize(inp: OptimizerInputs) -> OptimizationResult:
    """Continuous solve only. Raises ValueError on malformed input; never trades."""
    return continuous_result(build(inp))[0]

"""Integer stage (spec Section 6): turn the continuous optimum into whole lots and shares.

1. Cash sleeves trade whole shares, rounded toward the current holding (never past the optimum).
2. Each non-integer derivative position may take {floor, ceil, current} lots.
3. With <= ENUMERATE_MAX such positions every combination is scored (pruned on H1 first);
   beyond that, steepest single-lot moves from the rounded-toward-zero point.
4. Every candidate is scored with the full objective (slack penalties, exact FIFO tax) and must
   pass H1-H5 at the integer point.
5. If no integer point is feasible, de-risk from the CURRENT book: close derivative lots one at a
   time, best violation reduction per unit of expected return given up, never selling delivery.
   If limits are still breached: RISK_BREACH and protect mode (reducing orders only).
Paper mode only: nothing here places orders.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass

import numpy as np

from app.optimizer.evaluate import (
    FEASIBILITY_TOL,
    Evaluation,
    evaluate,
    score,
    tax_cost,
)
from app.optimizer.model import OptimizerInputs, ProblemData, build
from app.optimizer.problem import OptimizationResult, continuous_result

log = logging.getLogger(__name__)

ENUMERATE_MAX = 10  # spec: enumerate up to 3^10 combinations, otherwise greedy
ENUMERATE_CHUNK = 4_096  # rows scored per batch: bounds memory at ~6 MB per 200-column chunk
INT_TOL = 1e-6  # lots closer than this to an integer are already whole
GREEDY_MAX_STEPS = 500  # hard stop for the coordinate search; each step changes one lot


@dataclass(frozen=True)
class IntegerPlan:
    status: str  # "ok" | "derisked" | "RISK_BREACH"
    method: str  # "enumerate" | "greedy" | "derisk"
    units: dict[str, float]  # shares for cash sleeves, whole lots for F&O
    orders: dict[str, float]  # non-zero unit changes from the current book
    evaluation: Evaluation
    protect_mode: bool = False
    alerts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    continuous: OptimizationResult
    integer: IntegerPlan


def _current(d: ProblemData) -> np.ndarray:
    return np.array([c.current_units for c in d.inputs.candidates], float)


def _finish(d: ProblemData, units: np.ndarray, status: str, method: str, alerts: list[str]) -> IntegerPlan:
    ev = evaluate(d, units * d.scale)
    if ev.tax.rates_unverified:
        alerts.append("tax rates past the verified fiscal year: confirm the current schedule")
    current = _current(d)
    keys = d.keys
    return IntegerPlan(
        status=status, method=method, units={k: float(u) for k, u in zip(keys, units)},
        orders={k: float(u - c) for k, u, c in zip(keys, units, current) if abs(u - c) > INT_TOL},
        evaluation=ev, protect_mode=status == "RISK_BREACH", alerts=tuple(alerts),
    )


def _base_units(d: ProblemData, units: np.ndarray) -> tuple[np.ndarray, dict[int, list[float]]]:
    """Cash rounded toward current; derivative choices per spec 6 step 2."""
    base, choices = units.copy(), {}
    for j, c in enumerate(d.inputs.candidates):
        if c.is_cash:
            base[j] = c.current_units + math.trunc(units[j] - c.current_units)
        elif abs(units[j] - round(units[j])) <= INT_TOL:
            base[j] = round(units[j])
        else:
            choices[j] = sorted({math.floor(units[j]), math.ceil(units[j]), round(c.current_units)})
            base[j] = math.trunc(units[j])  # toward zero: the greedy start
    return base, choices


def _ranked(d: ProblemData, U: np.ndarray, tax: float) -> tuple[np.ndarray, np.ndarray]:
    """(violation, net objective) per row; tax is constant because cash rows are fixed."""
    s = score(d, U * d.scale)
    return s.violation, s.objective - tax


def _enumerate(d: ProblemData, base: np.ndarray, choices: dict[int, list[float]], tax: float) -> np.ndarray | None:
    """Score every {floor, ceil, current} combination in chunks (3^10 rows x 200 columns would be ~94 MB
    at once); H1 is checked first because it only needs one matrix-vector product."""
    free = list(choices)
    combos = itertools.product(*(choices[j] for j in free))
    best, best_obj = None, -np.inf
    while chunk := list(itertools.islice(combos, ENUMERATE_CHUNK)):
        U = np.tile(base, (len(chunk), 1))
        if free:
            U[:, free] = np.array(chunk, float)
        U = U[np.abs(U * d.scale) @ d.margin - d.margin_limit <= FEASIBILITY_TOL]  # H1 prune
        if not len(U):
            continue
        violation, objective = _ranked(d, U, tax)
        objective = np.where(violation <= FEASIBILITY_TOL, objective, -np.inf)
        i = int(np.argmax(objective))
        if objective[i] > best_obj:
            best, best_obj = U[i], objective[i]
    return best


def _greedy(d: ProblemData, base: np.ndarray, choices: dict[int, list[float]], tax: float) -> np.ndarray | None:
    """Steepest single-lot moves inside each position's [floor, ceil] / current range. An infeasible
    start first moves to reduce violation; once feasible, only feasible improving moves are taken."""
    cur = base.copy()
    v, f = (a[0] for a in _ranked(d, cur[None, :], tax))
    for _ in range(GREEDY_MAX_STEPS):
        moves = [(j, s) for j in choices for s in (-1.0, 1.0)
                 if min(choices[j]) <= cur[j] + s <= max(choices[j])]
        if not moves:
            break
        U = np.tile(cur, (len(moves), 1))
        for row, (j, s) in enumerate(moves):
            U[row, j] += s
        vs, fs = _ranked(d, U, tax)
        if v > FEASIBILITY_TOL:  # repair first
            better = vs < v - 1e-12
            pick = np.argmin(np.where(better, vs, np.inf))
        else:
            better = (vs <= FEASIBILITY_TOL) & (fs > f + 1e-12)
            pick = np.argmax(np.where(better, fs, -np.inf))
        if not better.any():
            break
        cur, v, f = U[pick], vs[pick], fs[pick]
    return cur if v <= FEASIBILITY_TOL else None


def round_solution(d: ProblemData, x: np.ndarray) -> IntegerPlan | None:
    """Best feasible integer point near the continuous optimum x (scaled), or None."""
    base, choices = _base_units(d, x / d.scale)
    tax = tax_cost(d, base * d.scale).cost
    method = "enumerate" if len(choices) <= ENUMERATE_MAX else "greedy"
    units = (_enumerate if method == "enumerate" else _greedy)(d, base, choices, tax)
    return None if units is None else _finish(d, units, "ok", method, [])


def _derisk_moves(d: ProblemData, units: np.ndarray) -> list[tuple[int, float]]:
    moves = []
    for j, c in enumerate(d.inputs.candidates):
        if c.is_cash or abs(units[j]) <= INT_TOL:
            continue
        new = units[j] - math.copysign(min(1.0, abs(units[j])), units[j])
        if c.max_trade_units is not None and abs(new - c.current_units) > c.max_trade_units + INT_TOL:
            continue  # H3 liquidity applies even in an emergency
        moves.append((j, new))
    return moves


def derisk(d: ProblemData, reason: str = "no feasible integer point") -> IntegerPlan:
    """Close derivative lots from the current book until H1-H5 hold, cheapest in return first."""
    units = _current(d)
    alerts = [f"{reason}: de-risking from the current book"]
    s = score(d, units[None, :] * d.scale)
    v, e = s.violation[0], s.expected[0]
    while v > FEASIBILITY_TOL:
        moves = _derisk_moves(d, units)
        if not moves:
            break
        U = np.tile(units, (len(moves), 1))
        for row, (j, new) in enumerate(moves):
            U[row, j] = new
        s = score(d, U * d.scale)
        gain, lost = v - s.violation, e - s.expected
        helps = gain > 1e-12
        if not helps.any():
            break
        ratio = np.where(helps, np.where(lost > 1e-12, gain / np.maximum(lost, 1e-12), np.inf), -np.inf)
        pick = max(range(len(moves)), key=lambda r: (ratio[r], gain[r]))
        units, v, e = U[pick], s.violation[pick], s.expected[pick]
    if v > FEASIBILITY_TOL:
        alerts.append("RISK_BREACH: hard limits still breached after closing every allowed derivative lot; "
                      "protect mode, reducing orders only")
        log.error("optimizer: RISK_BREACH, residual violation %.6f of equity", v)
        return _finish(d, units, "RISK_BREACH", "derisk", alerts)
    return _finish(d, units, "derisked", "derisk", alerts)


def plan(inp: OptimizerInputs) -> Plan:
    """Continuous solve, then the integer stage. Raises ValueError on malformed input."""
    d = build(inp)
    continuous, x = continuous_result(d)
    integer = round_solution(d, x) if x is not None else None
    if integer is None:
        reason = "continuous problem infeasible" if x is None else "no feasible integer point near the optimum"
        integer = derisk(d, reason)
    return Plan(continuous=continuous, integer=integer)

"""Evaluate candidate portfolios against the full Section 5 problem.

Used by the continuous result (metrics) and the integer stage (spec 6 step 4): hard-constraint
violations, the full objective including the soft-target slack penalties, and the delivery tax,
priced exactly from the FIFO ledger when one is supplied. The core is vectorised over rows so the
rounding stage can score thousands of lot combinations in one call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.optimizer import config as oc
from app.optimizer.model import ProblemData
from app.tax.lots import FyRealised

FEASIBILITY_TOL = 1e-6  # share of equity: solver noise, never a real breach
VIOLATION_KEYS = ("bounds", "trade_cap", "stress", "margin", "sell_budget")


@dataclass(frozen=True)
class TaxCost:
    cost: float  # share of equity (negative when a loss offsets gains already realised this year)
    exact: bool
    rates_unverified: bool = False


@dataclass(frozen=True)
class Scores:
    """Row-wise results for a batch of scaled positions X (rows = portfolios)."""

    objective: np.ndarray  # full objective excluding tax (tax is added by the caller when known)
    expected: np.ndarray
    violation: np.ndarray  # total hard-constraint excess, share of equity
    parts: dict[str, np.ndarray]  # per-family excess
    slacks: dict[str, np.ndarray]
    delta: np.ndarray
    gamma: np.ndarray
    vol_annual: np.ndarray
    worst_stress_loss: np.ndarray
    delivery_sold: np.ndarray


def score(d: ProblemData, X: np.ndarray) -> Scores:
    """Score each row of X without tax. Every hard limit is measured as its excess (>= 0)."""
    X = np.atleast_2d(X)
    inp, trade = d.inputs, X - d.current
    fx = X @ d.factor.T
    variance = d.inputs.horizon_days * np.sum(fx**2, axis=1)
    vol_annual = np.sqrt(oc.TRADING_DAYS_PER_YEAR) * np.linalg.norm(fx, axis=1)
    expected = X @ (d.exposure.T @ d.mu) + X @ d.carry
    delta, gamma, pnl = X @ d.beta_delta, X @ d.gamma, X @ d.stress.T
    idx = list(d.delivery)
    sold = np.clip(-trade[:, idx], 0.0, None).sum(axis=1) if idx else np.zeros(len(X))
    parts = {
        "bounds": (np.clip(d.lower - X, 0.0, None) + np.clip(X - d.upper, 0.0, None)).sum(axis=1),
        "trade_cap": np.clip(np.abs(trade) - d.trade_cap, 0.0, None).sum(axis=1),
        "stress": np.clip(-inp.stress_loss_max - pnl, 0.0, None).max(axis=1),
        "margin": np.clip(np.abs(X) @ d.margin - d.margin_limit, 0.0, None),
        "sell_budget": np.clip(sold - d.sell_budget, 0.0, None),
    }
    slacks = {
        "delta": np.clip(np.maximum(inp.corridor[0] - delta, delta - inp.corridor[1]), 0.0, None),
        "vol": np.clip(vol_annual - inp.vol_target, 0.0, None),
        "convexity": np.clip(d.gamma_floor - gamma, 0.0, None),
    }
    objective = (expected - 0.5 * oc.RISK_AVERSION * variance - np.abs(trade) @ d.cost
                 - oc.PENALTY_VOL * slacks["vol"] - oc.PENALTY_DELTA * slacks["delta"]
                 - oc.PENALTY_CONVEXITY * slacks["convexity"])
    return Scores(objective=objective, expected=expected, violation=sum(parts.values()), parts=parts,
                  slacks=slacks, delta=delta, gamma=gamma, vol_annual=vol_annual,
                  worst_stress_loss=np.clip(-pnl.min(axis=1), 0.0, None), delivery_sold=sold)


def tax_cost(d: ProblemData, x: np.ndarray, exact: bool = True) -> TaxCost:
    """Delivery tax for the sales implied by x. Exact FIFO when a ledger is supplied and `exact`;
    otherwise the linear marginal rate, clamped at 0 as in the convex solve.

    Sales are priced in sequence against one running FY total, so the exemption and loss set-off are
    used once across all stocks. The total does not depend on the order: the per-sale increments
    telescope to fy_tax(all sales) - fy_tax(already realised), plus the additive deferral penalties."""
    inp, idx = d.inputs, list(d.delivery)
    if not idx:
        return TaxCost(0.0, exact=True)
    if not exact or inp.tax_ledger is None:
        sold = np.clip(d.current[idx] - x[idx], 0.0, None)
        return TaxCost(float(np.clip(d.tax_linear, 0.0, None) @ sold), exact=False)
    total, unverified, fy = 0.0, False, inp.fy_realised
    for j in idx:
        c = inp.candidates[j]
        qty = round(c.current_units - x[j] / d.scale[j])
        if qty <= 0:
            continue
        sale = inp.tax_ledger.sale_tax(c.unit.symbol, qty, c.unit.value, inp.sale_date, fy)
        total += sale.total_cost
        unverified = unverified or sale.rates_unverified
        fy = FyRealised(st=fy.st + sale.st_gain, lt=fy.lt + sale.lt_gain)
    return TaxCost(total / inp.equity, exact=True, rates_unverified=unverified)


@dataclass(frozen=True)
class Evaluation:
    x: np.ndarray  # scaled positions
    objective: float  # full objective net of tax
    tax: TaxCost
    violations: dict[str, float]
    slacks: dict[str, float]
    metrics: dict[str, float]

    @property
    def violation(self) -> float:
        return sum(self.violations.values())

    @property
    def feasible(self) -> bool:
        return self.violation <= FEASIBILITY_TOL

    def units_dict(self, d: ProblemData) -> dict[str, float]:
        return {k: float(v) for k, v in zip(d.keys, self.x / d.scale)}


def evaluate(d: ProblemData, x: np.ndarray, exact_tax: bool = True) -> Evaluation:
    """Full evaluation of one scaled portfolio."""
    x = np.asarray(x, float)
    s, tax = score(d, x), tax_cost(d, x, exact=exact_tax)
    return Evaluation(
        x=x, objective=float(s.objective[0]) - tax.cost, tax=tax,
        violations={k: float(s.parts[k][0]) for k in VIOLATION_KEYS},
        slacks={k: float(v[0]) for k, v in s.slacks.items()},
        metrics={"delta": float(s.delta[0]), "gamma_1pct": float(s.gamma[0]),
                 "vol_annual": float(s.vol_annual[0]), "worst_stress_loss": float(s.worst_stress_loss[0]),
                 "delivery_sold": float(s.delivery_sold[0])},
    )


def units_to_x(d: ProblemData, units: np.ndarray) -> np.ndarray:
    return np.asarray(units, float) * d.scale


__all__ = ["FEASIBILITY_TOL", "Evaluation", "Scores", "TaxCost", "evaluate", "score", "tax_cost", "units_to_x"]

"""Constrained optimizer (spec Section 5): hard limits never relaxed, soft targets penalised in the
order vol > delta corridor > convexity, and per-unit sensitivities taken from the Phase 1 risk maths."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cvxpy")

from app.optimizer.candidates import Candidate, unit_sensitivities
from app.optimizer.problem import OptimizerInputs, optimize
from app.risk.positions import (
    DeliveryHolding,
    FuturePosition,
    IndexHolding,
    OptionPosition,
    Portfolio,
)
from app.risk.stress import SCENARIOS, scenario_pnl

EQUITY = 20_000_000.0  # one NIFTY lot (75 x 24,000) = 9% of equity, under the 15% capital floor
NIFTY = 24_000.0
INDEX_VOL = 0.20  # annualised


def _cov(vols: dict[str, float], corr: float = 0.5) -> pd.DataFrame:
    keys = list(vols)
    daily = np.array([vols[k] / math.sqrt(252) for k in keys])
    c = np.full((len(keys), len(keys)), corr)
    np.fill_diagonal(c, 1.0)
    return pd.DataFrame(c * np.outer(daily, daily), index=keys, columns=keys)


def _etf(current: float = 0.0) -> Candidate:
    return Candidate("NIFTYBEES", IndexHolding("NIFTYBEES", 250.0), "NIFTY", current_units=current, cost_rate=0.001)


def _inputs(cands, mu=None, corridor=(0.0, 2.0), cov=None, **kw) -> OptimizerInputs:
    return OptimizerInputs(
        equity=EQUITY,
        candidates=tuple(cands),
        expected_returns=mu or {"NIFTY": 0.05},
        cov_daily=cov if cov is not None else _cov({"NIFTY": INDEX_VOL}),
        corridor=corridor,
        breadth=0.0,
        vts=0.02,
        **kw,
    )


# --- per-unit sensitivities come from the Phase 1 maths and scale linearly ----------------------

def test_unit_sensitivities_match_phase1_and_scale_linearly() -> None:
    fut = Candidate("NIFTYFUT", FuturePosition("NIFTYFUT", 1, 75, NIFTY), "NIFTY", current_units=0, cost_rate=0.0002,
                    margin_per_unit=150_000.0)
    s = unit_sensitivities(fut, EQUITY, breadth=0.0)
    assert s.beta_delta == pytest.approx(75 * NIFTY / EQUITY)
    five = Portfolio(EQUITY, futures=(FuturePosition("NIFTYFUT", 5, 75, NIFTY),))
    for sc in SCENARIOS:
        assert 5 * s.stress[sc.name] == pytest.approx(scenario_pnl(five, sc) / EQUITY)


def test_option_carry_is_near_zero_when_implied_vol_equals_forecast_vol() -> None:
    put = Candidate("NIFTY_PE", OptionPosition("NIFTY_PE", 1, 75, NIFTY, 23_000.0, 30 / 365, INDEX_VOL, "PE"),
                    "NIFTY", current_units=0, cost_rate=0.0005)
    fair = unit_sensitivities(put, EQUITY, breadth=0.0).carry(daily_var=INDEX_VOL**2 / 252, horizon_days=5)
    rich = unit_sensitivities(put, EQUITY, breadth=0.0).carry(daily_var=(0.12**2) / 252, horizon_days=5)
    theta_only = unit_sensitivities(put, EQUITY, breadth=0.0).carry(daily_var=0.0, horizon_days=5)
    assert abs(fair) < 0.1 * abs(theta_only)  # theta and expected gamma P&L cancel at fair IV
    assert rich < 0  # long put bleeds when IV exceeds the vol forecast: shorting it earns carry


def test_template_must_be_one_unit() -> None:
    with pytest.raises(ValueError, match="one unit"):
        Candidate("NIFTYFUT", FuturePosition("NIFTYFUT", 2, 75, NIFTY), "NIFTY", current_units=0, cost_rate=0.0)


# --- hard constraints win over soft targets ----------------------------------------------------

def test_stress_limit_is_hard_and_overrides_the_delta_corridor() -> None:
    # crash scenario is -10%; a 4% loss cap allows at most 0.40 index delta, below the corridor
    res = optimize(_inputs([_etf()], corridor=(0.85, 1.15)))
    assert res.status == "optimal"
    assert res.metrics["worst_stress_loss"] <= 0.04 + 1e-6
    assert res.metrics["delta"] == pytest.approx(0.40, abs=1e-3)
    assert res.slacks["delta"] == pytest.approx(0.45, abs=1e-3)
    assert any("delta" in w for w in res.warnings)


def test_vol_target_is_given_up_last() -> None:
    # corridor wants >= 0.85 delta, vol target allows 0.13 / 0.20 = 0.65: the corridor yields
    res = optimize(_inputs([_etf()], corridor=(0.85, 1.15), stress_loss_max=1.0))
    assert res.metrics["vol_annual"] <= 0.13 + 1e-4
    assert res.metrics["delta"] == pytest.approx(0.65, abs=2e-3)
    assert res.slacks["vol"] == pytest.approx(0.0, abs=1e-5)
    assert res.slacks["delta"] == pytest.approx(0.20, abs=2e-3)


def test_corridor_is_respected_when_nothing_conflicts() -> None:
    res = optimize(_inputs([_etf()], corridor=(0.40, 0.60), stress_loss_max=1.0))
    assert 0.40 - 1e-5 <= res.metrics["delta"] <= 0.60 + 1e-5
    assert res.slacks["delta"] == pytest.approx(0.0, abs=1e-5)
    assert res.warnings == ()


def test_units_are_reported_in_shares_and_lots() -> None:
    res = optimize(_inputs([_etf()], corridor=(0.50, 0.50), stress_loss_max=1.0))
    assert res.units["NIFTYBEES"] == pytest.approx(0.50 * EQUITY / 250.0, rel=1e-3)


# --- delivery: sell budget and tax ---------------------------------------------------------------

def _stock(key: str, current_value: float, tax_rate: float = 0.0) -> Candidate:
    return Candidate(key, DeliveryHolding(key, 1_000.0, 1.0, 1.0), key, current_units=current_value / 1_000.0,
                     cost_rate=0.001, tax_rate=tax_rate)


def test_delivery_sell_budget_caps_selling_until_the_regime_is_confirmed() -> None:
    cov = _cov({"A": 0.25})
    held = _stock("A", 0.9 * EQUITY)
    locked = optimize(_inputs([held], mu={"A": 0.0}, cov=cov, corridor=(0.0, 0.2), stress_loss_max=1.0))
    freed = optimize(_inputs([held], mu={"A": 0.0}, cov=cov, corridor=(0.0, 0.2), stress_loss_max=1.0,
                             regime_confirmed=True))
    assert locked.metrics["delivery_sold"] == pytest.approx(0.10 * 0.9, abs=1e-4)
    assert freed.metrics["delta"] <= 0.2 + 1e-4


def test_tax_makes_the_optimizer_sell_the_cheaper_lot_first() -> None:
    cov = _cov({"A": 0.25, "B": 0.25}, corr=0.99)
    a, b = _stock("A", 0.4 * EQUITY, tax_rate=0.03), _stock("B", 0.4 * EQUITY, tax_rate=0.0)
    res = optimize(_inputs([a, b], mu={"A": 0.0, "B": 0.0}, cov=cov, corridor=(0.0, 0.6), stress_loss_max=1.0,
                           regime_confirmed=True))
    assert res.trades["B"] < res.trades["A"] <= 0  # B (no tax) is sold more


# --- capital floor, margin, infeasibility, validation -------------------------------------------

def test_futures_sleeve_disabled_when_one_lot_is_too_coarse() -> None:
    small_equity = 1_000_000.0  # one 75 x 24,000 lot = 180% of equity
    fut = Candidate("NIFTYFUT", FuturePosition("NIFTYFUT", 1, 75, NIFTY), "NIFTY", current_units=0, cost_rate=0.0002,
                    margin_per_unit=150_000.0)
    inputs = OptimizerInputs(equity=small_equity, candidates=(fut,), expected_returns={"NIFTY": 0.05},
                             cov_daily=_cov({"NIFTY": INDEX_VOL}), corridor=(0.4, 0.8), breadth=0.0, vts=0.02,
                             usable_stressed_margin=small_equity)
    res = optimize(inputs)
    assert res.units["NIFTYFUT"] == pytest.approx(0.0, abs=1e-6)
    assert "futures" in res.disabled_sleeves


def test_stressed_margin_caps_derivative_size() -> None:
    fut = Candidate("NIFTYFUT", FuturePosition("NIFTYFUT", 1, 75, NIFTY), "NIFTY", current_units=0, cost_rate=0.0002,
                    margin_per_unit=200_000.0)
    usable = 1_000_000.0  # 1.5 x 200k x |lots| <= 0.70 x 1.0M  ->  |lots| <= 2.33
    res = optimize(_inputs([fut], corridor=(0.85, 1.15), stress_loss_max=1.0, usable_stressed_margin=usable))
    assert abs(res.units["NIFTYFUT"]) <= 0.70 * usable / (1.5 * 200_000.0) + 1e-6
    assert res.units["NIFTYFUT"] > 1.0  # the cap binds; the optimizer did take a position


def test_infeasible_when_hard_limits_cannot_be_met() -> None:
    # 90% delivery, 4% stress cap needs delta <= 0.4, but the sell budget allows only 10% to go
    res = optimize(_inputs([_stock("A", 0.9 * EQUITY)], mu={"A": 0.0}, cov=_cov({"A": 0.25})))
    assert res.status == "infeasible"
    assert res.units == {}


def test_derivatives_require_usable_margin() -> None:
    fut = Candidate("NIFTYFUT", FuturePosition("NIFTYFUT", 1, 75, NIFTY), "NIFTY", current_units=0, cost_rate=0.0002,
                    margin_per_unit=150_000.0)
    with pytest.raises(ValueError, match="usable_stressed_margin"):
        optimize(_inputs([fut]))


def test_unknown_underlying_is_rejected() -> None:
    with pytest.raises(ValueError, match="cov_daily"):
        optimize(_inputs([_stock("ZZZ", 0.0)], mu={"ZZZ": 0.0}))

"""Integer stage (spec Section 6): whole lots and shares, every hard limit re-checked at the integer
point, exact FIFO tax, and the de-risk / protect-mode fallback when no integer point is feasible."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cvxpy")

from app.optimizer.candidates import Candidate
from app.optimizer.evaluate import evaluate, units_to_x
from app.optimizer.model import OptimizerInputs, build
from app.optimizer.rounding import derisk, plan
from app.risk.positions import DeliveryHolding, FuturePosition, IndexHolding
from app.tax.lots import FyRealised, TaxLedger, TaxLot, fy_tax, rates_for

EQUITY = 20_000_000.0
NIFTY = 24_000.0
VOL = 0.20
SALE_DATE = date(2025, 6, 1)


def _cov(keys, vol=VOL, corr=0.5) -> pd.DataFrame:
    daily = vol / math.sqrt(252)
    c = np.full((len(keys), len(keys)), corr)
    np.fill_diagonal(c, 1.0)
    return pd.DataFrame(c * daily**2, index=list(keys), columns=list(keys))


def _fut(key="NIFTYFUT", underlying="NIFTY", current=0.0, margin=200_000.0, **kw) -> Candidate:
    return Candidate(key, FuturePosition(key, 1, 75, NIFTY), underlying, current_units=current, cost_rate=0.0002,
                     margin_per_unit=margin, **kw)


def _stock(key: str, shares: float, price: float = 1_000.0) -> Candidate:
    return Candidate(key, DeliveryHolding(key, price, 1.0, 1.0), key, current_units=shares, cost_rate=0.001)


def _inputs(cands, mu, cov, corridor=(0.0, 2.0), **kw) -> OptimizerInputs:
    return OptimizerInputs(equity=EQUITY, candidates=tuple(cands), expected_returns=mu, cov_daily=cov,
                           corridor=corridor, breadth=0.0, vts=0.02, **kw)


# --- exact FIFO tax at the integer point ------------------------------------------------------------

def _two_stock_ledger() -> TaxLedger:
    return TaxLedger.from_lots([TaxLot("A", 1_000, 900.0, date(2023, 1, 1)),   # 100k long-term gain at 1,000
                                TaxLot("B", 1_000, 900.0, date(2023, 1, 1))])


def test_exact_tax_shares_one_exemption_across_stocks() -> None:
    inp = _inputs([_stock("A", 1_000), _stock("B", 1_000)], {"A": 0.0, "B": 0.0}, _cov(["A", "B"]),
                  regime_confirmed=True, tax_ledger=_two_stock_ledger(), sale_date=SALE_DATE)
    d = build(inp)
    ev = evaluate(d, units_to_x(d, np.array([0.0, 0.0])))
    expected = fy_tax(FyRealised(st=0.0, lt=200_000.0), rates_for(SALE_DATE))  # 75k above the 1.25L exemption
    assert ev.tax.exact
    assert ev.tax.cost * EQUITY == pytest.approx(expected)
    assert expected > 0  # each sale alone sits inside the exemption: pricing them separately would say 0


def test_a_loss_sale_is_a_credit_against_gains_already_realised() -> None:
    ledger = TaxLedger.from_lots([TaxLot("A", 100, 1_500.0, date(2025, 3, 1))])  # 50k short-term loss at 1,000
    inp = _inputs([_stock("A", 100)], {"A": 0.0}, _cov(["A"]), regime_confirmed=True, tax_ledger=ledger,
                  sale_date=SALE_DATE, fy_realised=FyRealised(st=80_000.0, lt=0.0))
    d = build(inp)
    ev = evaluate(d, units_to_x(d, np.array([0.0])))
    assert ev.tax.cost * EQUITY == pytest.approx(-50_000.0 * 0.20 * 1.04)


def test_ledger_must_match_the_delivery_holding() -> None:
    with pytest.raises(ValueError, match="tax ledger holds"):
        build(_inputs([_stock("A", 999)], {"A": 0.0}, _cov(["A"]), tax_ledger=_two_stock_ledger(),
                      sale_date=SALE_DATE))


def test_evaluation_reports_each_breached_hard_limit() -> None:
    d = build(_inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), usable_stressed_margin=1_000_000.0))
    ev = evaluate(d, units_to_x(d, np.array([5.0])))  # 5 lots: 9% x 5 = 45% delta, crash -10% -> 4.5% loss
    assert not ev.feasible
    assert ev.violations["margin"] > 0  # 1.5 x 200k x 5 > 0.7 x 1M
    assert ev.violations["stress"] == pytest.approx(0.45 * 0.10 - 0.04, abs=1e-6)


def test_stress_excess_is_the_worst_scenario_not_the_sum() -> None:
    d = build(_inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), usable_stressed_margin=50_000_000.0))
    ev = evaluate(d, units_to_x(d, np.array([10.0])))  # 90% delta: crash -9%, sharp_drop -4.5%
    assert ev.violations["stress"] == pytest.approx(0.90 * 0.10 - 0.04, abs=1e-6)


def test_margin_is_charged_on_short_lots_too() -> None:
    d = build(_inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), usable_stressed_margin=1_000_000.0))
    long, short = (evaluate(d, units_to_x(d, np.array([u]))) for u in (5.0, -5.0))
    assert long.violations["margin"] > 0
    assert short.violations["margin"] == pytest.approx(long.violations["margin"])


# --- rounding --------------------------------------------------------------------------------------

def test_rounds_to_whole_lots_that_still_meet_the_margin_limit() -> None:
    # continuous optimum is 2.33 lots (H1 binds); 3 lots breaches margin, so the plan holds 2
    inp = _inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), corridor=(0.85, 1.15), stress_loss_max=1.0,
                  usable_stressed_margin=1_000_000.0)
    result = plan(inp)
    assert result.continuous.units["NIFTYFUT"] == pytest.approx(2.333, abs=1e-2)
    assert result.integer.status == "ok"
    assert result.integer.units["NIFTYFUT"] == 2
    assert result.integer.evaluation.feasible


def test_rounding_rechecks_the_stress_limit_at_the_integer_point() -> None:
    # crash -10% and a 4% cap allow 4.44 lots; margin is ample, so only H2 rules out the ceiling
    inp = _inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), corridor=(0.85, 1.15),
                  usable_stressed_margin=50_000_000.0)
    result = plan(inp)
    assert result.continuous.units["NIFTYFUT"] == pytest.approx(0.40 / 0.09, abs=1e-2)
    assert result.integer.units["NIFTYFUT"] == 4
    assert result.integer.evaluation.metrics["worst_stress_loss"] <= 0.04


def test_chunked_enumeration_finds_the_same_best_point(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.optimizer import rounding

    inp = _inputs([_fut()], {"NIFTY": 0.05}, _cov(["NIFTY"]), corridor=(0.85, 1.15),
                  usable_stressed_margin=50_000_000.0)
    whole = plan(inp).integer.units
    monkeypatch.setattr(rounding, "ENUMERATE_CHUNK", 1)  # one combination per batch
    assert plan(inp).integer.units == whole == {"NIFTYFUT": 4.0}


def test_cash_trades_are_whole_shares_rounded_toward_the_current_holding() -> None:
    etf = Candidate("NIFTYBEES", IndexHolding("NIFTYBEES", 250.0), "NIFTY", current_units=10_000.4, cost_rate=0.001)
    result = plan(_inputs([etf], {"NIFTY": 0.05}, _cov(["NIFTY"]), corridor=(0.5, 0.5), stress_loss_max=1.0))
    traded = result.integer.units["NIFTYBEES"] - 10_000.4
    assert traded == pytest.approx(round(traded))  # whole shares traded
    assert abs(traded) <= abs(result.continuous.trades["NIFTYBEES"])  # never trades past the optimum


def test_many_fractional_derivatives_use_greedy_search_and_stay_feasible() -> None:
    # 11 identical names: the vol target spreads the book to ~1.13 lots each, all fractional
    keys = [f"U{i}" for i in range(11)]
    inp = _inputs([_fut(f"{k}FUT", k, margin=150_000.0) for k in keys], dict.fromkeys(keys, 0.004),
                  _cov(keys, corr=0.1), stress_loss_max=1.0, usable_stressed_margin=4_000_000.0)
    result = plan(inp)
    assert all(not float(u).is_integer() for u in result.continuous.units.values())
    assert result.integer.method == "greedy"
    assert result.integer.evaluation.feasible
    assert all(float(u).is_integer() for u in result.integer.units.values())
    d = build(inp)
    start = evaluate(d, units_to_x(d, np.ones(len(keys))))  # every position rounded toward zero
    assert result.integer.evaluation.objective > start.objective


def test_integer_plan_prices_its_sales_with_the_exact_ledger() -> None:
    ledger = TaxLedger.from_lots([TaxLot("A", 1_000, 800.0, date(2023, 1, 1)),   # long-term
                                  TaxLot("B", 1_000, 800.0, date(2025, 3, 1))])  # short-term
    result = plan(_inputs([_stock("A", 1_000), _stock("B", 1_000)], {"A": 0.0, "B": 0.0},
                          _cov(["A", "B"], vol=0.25, corr=0.99), corridor=(0.0, 0.09), stress_loss_max=1.0,
                          regime_confirmed=True, tax_ledger=ledger, sale_date=SALE_DATE))
    units = result.integer.units
    sold_a, sold_b = 1_000 - units["A"], 1_000 - units["B"]
    assert sold_a + sold_b > 0 and float(sold_a).is_integer() and float(sold_b).is_integer()
    expected = fy_tax(FyRealised(st=200.0 * sold_b, lt=200.0 * sold_a), rates_for(SALE_DATE))
    assert result.integer.evaluation.tax.exact
    assert result.integer.evaluation.tax.cost * EQUITY == pytest.approx(expected)


# --- de-risk and protect mode ----------------------------------------------------------------------

def test_derisk_closes_the_lowest_return_lots_first_and_never_sells_delivery() -> None:
    cov = _cov(["A", "B", "S"])
    hi, lo = _fut("AFUT", "A", current=2.0), _fut("BFUT", "B", current=2.0)
    stock = _stock("S", 500.0)
    # 1.5 x 200k x lots <= 0.7 x 1.29M  ->  at most 3.01 lots: one lot must go
    d = build(_inputs([hi, lo, stock], {"A": 0.10, "B": 0.0, "S": 0.0}, cov, stress_loss_max=1.0,
                      usable_stressed_margin=1_290_000.0))
    out = derisk(d)
    assert out.status == "derisked"
    assert out.units == {"AFUT": 2.0, "BFUT": 1.0, "S": 500.0}
    assert out.evaluation.feasible


def test_risk_breach_enters_protect_mode_with_reducing_orders_only() -> None:
    # 90% delivery, crash cap 4%: no derivative can fix it and de-risk may not sell delivery
    fut = _fut(current=3.0, min_units=0.0)
    inp = _inputs([_stock("A", 18_000.0), fut], {"A": 0.0, "NIFTY": 0.0}, _cov(["A", "NIFTY"]),
                  usable_stressed_margin=5_000_000.0)
    result = plan(inp)
    out = result.integer
    assert result.continuous.status == "infeasible"
    assert out.status == "RISK_BREACH" and out.protect_mode
    assert out.units["A"] == 18_000.0  # delivery untouched
    assert out.units["NIFTYFUT"] == 0.0  # every long lot closed
    assert all(abs(new) <= abs(old) for old, new in [(3.0, out.units["NIFTYFUT"])])
    assert any("RISK_BREACH" in a for a in out.alerts)


def test_derisk_respects_liquidity_caps() -> None:
    fut = _fut(current=5.0, max_trade_units=1.0)
    d = build(_inputs([fut], {"NIFTY": 0.0}, _cov(["NIFTY"]), stress_loss_max=1.0,
                      usable_stressed_margin=1_000_000.0))
    out = derisk(d)
    assert out.units["NIFTYFUT"] == 4.0
    assert out.status == "RISK_BREACH"

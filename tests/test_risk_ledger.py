"""Phase 1 risk ledger: effective beta, Black-76, risk vector, collateral, stress grid, capital floor, endpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.risk.beta import effective_beta, estimate_betas, shrink_beta
from app.risk.capital import futures_lot_step, sleeve_status
from app.risk.collateral import CollateralItem, margin_check, stressed_usable_margin, usable_margin
from app.risk.exposure import risk_vector
from app.risk.positions import DeliveryHolding, FuturePosition, IndexHolding, OptionPosition, Portfolio
from app.risk.pricing import black76
from app.risk.stress import SCENARIOS, stress_report
from tests.test_api_endpoints import _build_test_client

EQUITY = 1_000_000.0


# --- effective beta (spec 2) -------------------------------------------------------------------

def test_effective_beta_is_continuous_across_zero_breadth() -> None:
    just_below = effective_beta(1.0, 1.4, breadth=-1e-6)
    just_above = effective_beta(1.0, 1.4, breadth=1e-6)
    assert abs(just_below - just_above) < 1e-4


def test_effective_beta_keeps_floor_of_downside_premium_in_strong_tape() -> None:
    assert effective_beta(1.0, 1.4, breadth=1.0) == pytest.approx(1.0 + 0.25 * 0.4)


def test_effective_beta_never_below_symmetric_beta() -> None:
    assert effective_beta(1.2, 0.9, breadth=-1.0) == pytest.approx(1.2)


def test_shrink_beta_pulls_toward_one() -> None:
    assert shrink_beta(2.0) == pytest.approx(0.67 * 2.0 + 0.33)
    assert shrink_beta(1.0) == pytest.approx(1.0)


def test_estimate_betas_finds_higher_downside_beta() -> None:
    rng = np.random.default_rng(7)
    idx = rng.normal(0, 0.01, 2000)
    asset = np.where(idx < 0, 1.6 * idx, 0.8 * idx) + rng.normal(0, 0.002, 2000)
    beta, beta_down = estimate_betas(asset, idx, window=2000)
    assert beta_down > beta


def test_estimate_betas_rejects_short_or_mismatched_history() -> None:
    with pytest.raises(ValueError):
        estimate_betas(np.zeros(10), np.zeros(10), window=120)
    with pytest.raises(ValueError):
        estimate_betas(np.zeros(200), np.zeros(199), window=120)


# --- Black-76 (spec 2, 7) ----------------------------------------------------------------------

def test_black76_put_call_parity() -> None:
    f, k, t, r, vol = 22000.0, 21800.0, 0.08, 0.065, 0.14
    call = black76(f, k, t, r, vol, "CE")
    put = black76(f, k, t, r, vol, "PE")
    assert call.price - put.price == pytest.approx(np.exp(-r * t) * (f - k), rel=1e-9)


def test_black76_delta_and_gamma_match_finite_differences() -> None:
    f, k, t, r, vol, h = 22000.0, 22100.0, 0.05, 0.065, 0.15, 1.0
    up, mid, dn = (black76(x, k, t, r, vol, "CE") for x in (f + h, f, f - h))
    assert mid.delta == pytest.approx((up.price - dn.price) / (2 * h), rel=1e-4)
    assert mid.gamma == pytest.approx((up.price - 2 * mid.price + dn.price) / h**2, rel=1e-3)


def test_black76_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        black76(22000.0, 22000.0, 0.05, 0.065, 0.15, "XX")
    with pytest.raises(ValueError):
        black76(-1.0, 22000.0, 0.05, 0.065, 0.15, "CE")


# --- risk vector (spec 2) ----------------------------------------------------------------------

def _future(lots: int, price: float = 20000.0, lot_size: int = 50) -> FuturePosition:
    return FuturePosition(symbol="NIFTY-FUT", lots=lots, lot_size=lot_size, price=price, beta=1.0, beta_down=1.0)


def _option(lots: int, option_type: str = "PE", strike: float = 19500.0) -> OptionPosition:
    return OptionPosition(symbol="NIFTY-OPT", lots=lots, lot_size=50, underlying=20000.0, strike=strike,
                          t_years=30 / 365, iv=0.15, option_type=option_type, beta=1.0, beta_down=1.0)


def test_one_index_future_worth_equity_is_delta_one() -> None:
    pf = Portfolio(equity=EQUITY, futures=(_future(1, price=20000.0, lot_size=50),))  # 1,000,000 notional
    assert risk_vector(pf, breadth=0.0).delta == pytest.approx(1.0)


def test_delivery_delta_uses_effective_beta() -> None:
    pf = Portfolio(equity=EQUITY, delivery=(DeliveryHolding(symbol="X", value=500_000.0, beta=1.0, beta_down=1.4),))
    expected = 0.5 * effective_beta(1.0, 1.4, breadth=-0.5)
    assert risk_vector(pf, breadth=-0.5).delta == pytest.approx(expected)


def test_index_holding_counts_at_beta_one() -> None:
    pf = Portfolio(equity=EQUITY, index=(IndexHolding(symbol="NIFTYBEES", value=250_000.0),))
    assert risk_vector(pf, breadth=0.0).delta == pytest.approx(0.25)


def test_short_options_carry_negative_gamma_and_positive_theta() -> None:
    rv = risk_vector(Portfolio(equity=EQUITY, options=(_option(-2),)), breadth=0.0)
    assert rv.gamma_1pct < 0 and rv.theta > 0 and rv.vega < 0


def test_risk_vector_breaks_delta_down_by_sleeve() -> None:
    pf = Portfolio(equity=EQUITY, index=(IndexHolding(symbol="I", value=100_000.0),), futures=(_future(-1),))
    rv = risk_vector(pf, breadth=0.0)
    assert rv.by_sleeve["index"] == pytest.approx(0.1)
    assert rv.by_sleeve["futures"] == pytest.approx(-1.0)
    assert rv.delta == pytest.approx(sum(rv.by_sleeve.values()))


def test_portfolio_rejects_non_positive_equity() -> None:
    with pytest.raises(ValueError):
        Portfolio(equity=0.0)


# --- collateral (spec 3.1) ---------------------------------------------------------------------

def test_non_cash_collateral_capped_at_cash_component() -> None:
    items = (CollateralItem(value=100_000.0, haircut=0.0, is_cash_equivalent=True),
             CollateralItem(value=500_000.0, haircut=0.2, is_cash_equivalent=False))
    m = usable_margin(items)
    assert m.cash_component == pytest.approx(100_000.0)
    assert m.non_cash_component == pytest.approx(400_000.0)
    assert m.usable == pytest.approx(200_000.0)


def test_cash_equivalents_are_haircut_and_unsettled_counts_zero() -> None:
    items = (CollateralItem(value=100_000.0, haircut=0.1, is_cash_equivalent=True),
             CollateralItem(value=50_000.0, haircut=0.0, is_cash_equivalent=True, settled=False))
    assert usable_margin(items).cash_component == pytest.approx(90_000.0)


def test_stressed_margin_drops_prices_and_raises_haircuts() -> None:
    items = (CollateralItem(value=200_000.0, haircut=0.0, is_cash_equivalent=True, beta_down=0.0),
             CollateralItem(value=200_000.0, haircut=0.2, is_cash_equivalent=False, beta_down=1.5))
    stressed = stressed_usable_margin(items)
    # cash-eq: 200k * (1 - 0.10); non-cash: 200k * (1 - 0.15) * (1 - 0.30)
    assert stressed.cash_component == pytest.approx(180_000.0)
    assert stressed.non_cash_component == pytest.approx(200_000.0 * 0.85 * 0.70)
    assert stressed.usable < usable_margin(items).usable


def test_margin_check_applies_span_multiplier_and_buffer() -> None:
    ok = margin_check(required=100_000.0, usable=1_000_000.0, usable_stressed=300_000.0)
    assert ok.passes  # 150k <= 0.70 * 300k
    bad = margin_check(required=200_000.0, usable=1_000_000.0, usable_stressed=300_000.0)
    assert not bad.passes  # 300k > 210k


def test_collateral_rejects_invalid_haircut() -> None:
    with pytest.raises(ValueError):
        CollateralItem(value=1.0, haircut=1.5, is_cash_equivalent=True)


# --- stress grid (spec 7) ----------------------------------------------------------------------

def test_single_grid_contains_crash_and_vol_shock() -> None:
    names = {s.name for s in SCENARIOS}
    assert {"crash", "sharp_drop", "drift_down", "rally", "melt_up", "vol_shock_flat"} <= names


def test_long_put_reduces_crash_loss() -> None:
    book = (DeliveryHolding(symbol="X", value=800_000.0, beta=1.0, beta_down=1.2),)
    naked = stress_report(Portfolio(equity=EQUITY, delivery=book))
    hedged = stress_report(Portfolio(equity=EQUITY, delivery=book, options=(_option(4, "PE", 19000.0),)))
    assert hedged.by_scenario["crash"] > naked.by_scenario["crash"]


def test_crash_uses_downside_beta() -> None:
    pf = Portfolio(equity=EQUITY, delivery=(DeliveryHolding(symbol="X", value=1_000_000.0, beta=1.0, beta_down=1.5),))
    assert stress_report(pf).by_scenario["crash"] == pytest.approx(-0.15 * 1_000_000.0)


def test_short_strangle_worst_case_is_a_tail_move() -> None:
    pf = Portfolio(equity=EQUITY, options=(_option(-5, "PE", 19000.0), _option(-5, "CE", 21000.0)))
    report = stress_report(pf)
    assert report.worst_loss > 0
    assert report.worst_scenario in {"crash", "melt_up"}


def test_stress_limit_flag() -> None:
    pf = Portfolio(equity=EQUITY, delivery=(DeliveryHolding(symbol="X", value=1_000_000.0, beta=1.0, beta_down=1.0),))
    assert stress_report(pf).breaches_limit  # 10% crash loss > 4% limit


# --- capital floor (spec 11) -------------------------------------------------------------------

def test_coarse_futures_lot_disables_futures_sleeve() -> None:
    assert futures_lot_step(lot_size=75, price=24000.0, equity=500_000.0) == pytest.approx(3.6)
    status = sleeve_status(lot_size=75, price=24000.0, equity=500_000.0)
    assert status["futures"] is False and status["index_etf"] is True


def test_fine_lot_keeps_futures_sleeve() -> None:
    assert sleeve_status(lot_size=75, price=24000.0, equity=20_000_000.0)["futures"] is True


# --- endpoint ----------------------------------------------------------------------------------

LEDGER_PAYLOAD = {
    "equity": EQUITY,
    "breadth": -0.2,
    "required_margin": 50_000.0,
    "index": [{"symbol": "NIFTYBEES", "value": 200_000.0}],
    "delivery": [{"symbol": "RELIANCE", "value": 300_000.0, "beta": 1.0, "beta_down": 1.2}],
    "futures": [{"symbol": "NIFTY-FUT", "lots": -1, "lot_size": 50, "price": 20000.0}],
    "options": [{"symbol": "NIFTY-PE", "lots": 2, "lot_size": 50, "underlying": 20000.0, "strike": 19500.0,
                 "t_years": 0.08, "iv": 0.15, "option_type": "PE"}],
    "collateral": [{"value": 300_000.0, "haircut": 0.1, "is_cash_equivalent": True, "beta_down": 0.0},
                   {"value": 300_000.0, "haircut": 0.2, "is_cash_equivalent": False}],
    "index_lot_size": 75,
    "index_price": 24000.0,
}


def test_ledger_endpoint_reports_all_sections(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.post("/risk/ledger", json=LEDGER_PAYLOAD)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert {"risk_vector", "margin", "stress", "sleeves", "warnings"} <= body.keys()
    assert body["margin"]["status"] in {"pass", "fail"}
    assert len(body["stress"]["by_scenario"]) == len(SCENARIOS)


def test_ledger_endpoint_reports_unknown_margin_when_not_supplied(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.post("/risk/ledger", json={**LEDGER_PAYLOAD, "required_margin": None})
    assert resp.status_code == 200
    assert resp.json()["margin"]["status"] == "unknown"


def test_ledger_endpoint_requires_key_in_every_mode(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, send_key=False, auth_mode="prototype")
    assert client.post("/risk/ledger", json=LEDGER_PAYLOAD).status_code in {401, 403}


def test_ledger_endpoint_rejects_invalid_input(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    assert client.post("/risk/ledger", json={**LEDGER_PAYLOAD, "equity": -5}).status_code == 422

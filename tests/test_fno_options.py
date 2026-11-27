"""Tests for Black-Scholes Greeks and Option Chain analytics."""

from __future__ import annotations

import numpy as np

from app.models.options import analyze_option_chain, black_scholes_greeks


def test_black_scholes_put_call_parity_and_bounds() -> None:
    s, k, t, r, vol = 25000.0, 25000.0, 7.0 / 365.0, 0.065, 0.15
    ce = black_scholes_greeks(s, k, t, r, vol, "CE")
    pe = black_scholes_greeks(s, k, t, r, vol, "PE")

    assert 0.0 < ce["delta"] < 1.0
    assert -1.0 < pe["delta"] < 0.0
    assert ce["gamma"] > 0 and ce["vega"] > 0
    # Put-Call Parity: C - P = S - K * exp(-rT)
    assert np.isclose(ce["price"] - pe["price"], s - k * np.exp(-r * t), atol=1e-4)


def test_analyze_option_chain_pcr_and_max_pain() -> None:
    rows = [
        {
            "expiry": "2026-12-01",
            "strike_price": 24900,
            "underlying_spot_price": 25010,
            "call_options": {"market_data": {"ltp": 180, "oi": 1000, "volume": 500}, "option_greeks": {"iv": 14.0, "delta": 0.65}},
            "put_options": {"market_data": {"ltp": 60, "oi": 3000, "volume": 900}, "option_greeks": {"iv": 15.0, "delta": -0.35}},
        },
        {
            "expiry": "2026-12-01",
            "strike_price": 25000,
            "underlying_spot_price": 25010,
            "call_options": {"market_data": {"ltp": 110, "oi": 5000, "volume": 1200}, "option_greeks": {"iv": 13.5, "delta": 0.52}},
            "put_options": {"market_data": {"ltp": 100, "oi": 5000, "volume": 1100}, "option_greeks": {"iv": 14.2, "delta": -0.48}},
        },
        {
            "expiry": "2026-12-01",
            "strike_price": 25100,
            "underlying_spot_price": 25010,
            "call_options": {"market_data": {"ltp": 55, "oi": 4000, "volume": 800}, "option_greeks": {"iv": 13.0, "delta": 0.35}},
            "put_options": {"market_data": {"ltp": 160, "oi": 1000, "volume": 400}, "option_greeks": {"iv": 14.0, "delta": -0.65}},
        },
    ]
    res = analyze_option_chain(rows, window_strikes=5)
    assert res["atm_strike"] == 25000
    assert res["max_pain"] == 25000
    assert np.isclose(res["pcr_oi"], 9000.0 / 10000.0)
    assert res["atm_straddle"] == 210.0

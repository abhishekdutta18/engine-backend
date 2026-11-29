"""Tests for Autonomous Autopilot, Live Tick MTM/Reconciliation, and Budgeted Stock+F&O Portfolio."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from tests.conftest import make_synthetic_ohlcv
from tests.test_api_endpoints import _build_test_client


def test_live_tick_mtm_and_target_hit_reconciliation(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    df = make_synthetic_ohlcv(140, seed=5)
    bars = [
        {
            "symbol": "TICK_AUTOPILOT",
            "ts": str(r["ts"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for _, r in df.iterrows()
    ]
    assert client.post("/feed", json={"bars": bars, "timeframe": "1h"}).status_code == 200

    # Log a directional BUY trade
    t = client.post(
        "/journal/trade",
        json={
            "symbol": "TICK_AUTOPILOT",
            "timeframe": "1h",
            "horizon": 5,
            "action": "BUY",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "target_price": 106.0,
            "position_size_pct": 20.0,
            "confidence_pct": 65,
            "z_score": 0.5,
            "notes": "autopilot|alloc_inr=20000.00",
        },
    )
    assert t.status_code == 200

    # Ingest a live tick at 103.0 -> updates unrealized P&L (+3% of 20,000 = +600 INR)
    client.post("/ticks/ingest", json={"feeds": {"TICK_AUTOPILOT": {"ltpc": {"ltp": 103.0, "ltq": 10}}}})
    j1 = client.get("/journal/trades").json()
    assert j1["summary"]["open_count"] == 1
    assert j1["summary"]["total_unrealized_pnl_inr"] == 600.0

    # Ingest a live tick crossing target (107.0 >= 106.0) -> auto-closes as TARGET_HIT (+1200 INR)
    client.post("/ticks/ingest", json={"feeds": {"TICK_AUTOPILOT": {"ltpc": {"ltp": 107.0, "ltq": 10}}}})
    rec = client.post("/journal/reconcile", json={"symbol": "TICK_AUTOPILOT"}).json()
    assert rec["summary"]["open_count"] == 0
    assert rec["summary"]["target_hits"] == 1
    # Gross +6% of 20,000 = +1200 INR, minus round-trip cost (fees + slippage) on the allocation
    from app.main import get_service

    cost_bps = get_service()._round_trip_cost_bps()
    assert rec["summary"]["total_realized_pnl_inr"] == round(1200.0 - 20000.0 * cost_bps / 10000.0, 2)


def test_autopilot_run_and_budgeted_portfolio(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    for sym, seed in [("STK_A", 11), ("STK_B", 22), ("NSE_INDEX|Nifty 50", 33)]:
        df = make_synthetic_ohlcv(140, seed=seed)
        bars = [
            {
                "symbol": sym,
                "ts": str(r["ts"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
            for _, r in df.iterrows()
        ]
        assert client.post("/feed", json={"bars": bars, "timeframe": "1d"}).status_code == 200
        assert client.post("/feed", json={"bars": bars, "timeframe": "1h"}).status_code == 200

    run_res = client.post(
        "/autopilot/run",
        json={"budget_inr": 100000.0, "horizon": 5, "timeframe": "1h", "symbols": ["STK_A", "STK_B"]},
    )
    assert run_res.status_code == 200
    assert "journal_summary" in run_res.json()

    mock_chain = {
        "spot": 25000.0,
        "expiry": "2026-12-03",
        "pcr_oi": 1.2,
        "max_pain": 25100.0,
        "atm_strike": 25000.0,
        "atm_straddle": 300.0,
        "atm_implied_move_pct": 0.012,
        "strikes": [
            {
                "strike": 25000.0,
                "ce_ltp": 160.0,
                "pe_ltp": 140.0,
                "ce_delta": 0.52,
                "pe_delta": -0.48,
                "ce_iv": 13.5,
                "pe_iv": 14.0,
                "ce_instrument_key": "NSE_FO|50001",
                "pe_instrument_key": "NSE_FO|50002",
            }
        ],
    }
    lot_size = 75
    portfolio_req = {
        "budget_inr": 100000.0,
        "equity_split": 0.75,
        "horizon": 5,
        "timeframe": "1d",
        "symbols": ["STK_A", "STK_B"],
        "log_paper_trades": True,
    }
    from app.service import EngineService

    real_make_decision = EngineService.make_decision

    def bullish_underlying(self, symbol, *args, **kwargs):
        dec = real_make_decision(self, symbol, *args, **kwargs)
        if symbol in {"NSE_INDEX|Nifty 50", "BTC-USD"}:
            return {**dec, "action": "BUY", "z_score": 0.8}
        return dec

    with patch("app.service.EngineService.get_option_chain", return_value=mock_chain), patch(
        "app.data.upstox_feed.UpstoxFeedClient.fetch_option_lot_size", return_value=lot_size
    ):
        hold_res = client.post("/autopilot/build-portfolio", json={**portfolio_req, "log_paper_trades": False})
        with patch("app.service.EngineService.make_decision", bullish_underlying):
            port_res = client.post("/autopilot/build-portfolio", json=portfolio_req)

    assert port_res.status_code == 200
    body = port_res.json()
    assert body["equity_allocated_inr"] <= body["equity_budget_inr"]
    assert body["fno_allocated_inr"] <= body["fno_budget_inr"]
    assert len(body["fno_legs"]) == 1
    leg = body["fno_legs"][0]
    # Sized in whole exchange lots and keyed by the real Upstox instrument, never a synthetic label
    assert leg["instrument_key"] == "NSE_FO|50001"
    assert leg["units"] == leg["lots"] * lot_size and leg["lots"] >= 1
    assert leg["allocated_inr"] == round(leg["units"] * 160.0, 2)

    # A HOLD on the underlying never buys premium; the skip is explained in fno_note
    hold_body = hold_res.json()
    assert hold_res.status_code == 200
    assert hold_body["fno_legs"] == []
    assert "HOLD" in hold_body["fno_note"]

    mock_deribit = {
        "instrument": "BTC-26MAR27-60000-C",
        "option_type": "CE",
        "strike": 60000.0,
        "expiry": "26MAR27",
        "premium": 1200.0,
        "mark_iv": 62.5,
        "underlying_price": 59500.0,
        "open_interest": 500.0,
    }
    crypto_req = {**portfolio_req, "market": "crypto"}
    with patch("app.engine.autopilot.fetch_deribit_atm_option", return_value=mock_deribit), patch(
        "app.service.EngineService.make_decision", bullish_underlying
    ):
        small_res = client.post("/autopilot/build-portfolio", json={**crypto_req, "log_paper_trades": False})
        c_res = client.post("/autopilot/build-portfolio", json={**crypto_req, "budget_inr": 500000.0})

    # Deribit premium is USD: $1,200 x USD_INR_RATE (85) = Rs 102,000 > the Rs 25,000 F&O sleeve
    assert small_res.status_code == 200
    assert small_res.json()["fno_legs"] == []
    assert "budget" in small_res.json()["fno_note"]

    assert c_res.status_code == 200
    c_body = c_res.json()
    btc_leg = next(l for l in c_body["fno_legs"] if l["instrument"] == "BTC-26MAR27-60000-C")
    assert btc_leg["currency"] == "USD"
    assert btc_leg["allocated_inr"] == 1200.0 * c_body["usd_inr_rate"]
    assert btc_leg["allocated_inr"] <= c_body["fno_budget_inr"]

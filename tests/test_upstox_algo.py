"""Tests for Upstox V3 Algo Trading API and safety kill-switches."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from tests.conftest import make_synthetic_ohlcv
from tests.test_api_endpoints import _build_test_client


def test_algo_dry_run_and_kill_switch(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # Dry-run succeeds without touching Upstox live order API
    dry = client.post(
        "/algo/order",
        json={
            "instrument_token": "NSE_EQ|INE002A01018",
            "transaction_type": "BUY",
            "quantity": 2,
            "order_type": "LIMIT",
            "price": 1400.0,
            "product": "I",
            "dry_run": True,
        },
    )
    assert dry.status_code == 200
    body = dry.json()
    assert body["mode"] == "DRY_RUN"
    assert body["executed"] is False
    assert body["estimated_value_inr"] == 2800.0

    # MARKET order without reference price fails closed
    no_ref = client.post(
        "/algo/order",
        json={
            "instrument_token": "NSE_EQ|UNKNOWN",
            "transaction_type": "BUY",
            "quantity": 1,
            "order_type": "MARKET",
            "product": "I",
            "dry_run": True,
        },
    )
    assert no_ref.status_code == 400
    assert "no reference price available" in no_ref.json()["detail"]

    # Live execution is blocked when ALGO_LIVE_TRADING=false (even if confirm_live=True)
    blocked = client.post(
        "/algo/order",
        json={
            "instrument_token": "NSE_EQ|INE002A01018",
            "transaction_type": "BUY",
            "quantity": 1,
            "order_type": "LIMIT",
            "price": 1400.0,
            "product": "I",
            "dry_run": False,
            "confirm_live": True,
        },
    )
    assert blocked.status_code == 400
    assert "Live trading blocked" in blocked.json()["detail"]

    # Order value exceeding ALGO_MAX_ORDER_VALUE_INR (100,000) is rejected even in dry-run
    capped = client.post(
        "/algo/order",
        json={
            "instrument_token": "NSE_EQ|INE002A01018",
            "transaction_type": "BUY",
            "quantity": 100,
            "order_type": "LIMIT",
            "price": 2000.0,
            "dry_run": True,
        },
    )
    assert capped.status_code == 400
    assert "exceeds ALGO_MAX_ORDER_VALUE_INR" in capped.json()["detail"]


def test_algo_account_and_execute_decision_dry_run(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    df = make_synthetic_ohlcv(140, seed=19)
    bars = [
        {
            "symbol": "ALGO_SYM",
            "ts": str(r["ts"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for _, r in df.iterrows()
    ]
    assert client.post("/feed", json={"bars": bars}).status_code == 200

    with (
        patch("app.data.upstox_feed.UpstoxFeedClient.fetch_funds_and_margin", return_value={"equity": {"available_margin": 125000.0}}),
        patch("app.data.upstox_feed.UpstoxFeedClient.fetch_positions", return_value=[]),
        patch("app.data.upstox_feed.UpstoxFeedClient.fetch_holdings", return_value=[]),
        patch("app.data.upstox_feed.UpstoxFeedClient.fetch_order_book", return_value=[]),
    ):
        acc = client.get("/algo/account")
        assert acc.status_code == 200
        assert acc.json()["funds"]["equity"]["available_margin"] == 125000.0
        assert acc.json()["algo_live_trading"] is False

    # Either produces a valid DRY_RUN order or cleanly rejects HOLD
    exec_res = client.post(
        "/algo/execute-decision",
        json={"symbol": "ALGO_SYM", "capital_inr": 100000.0, "horizon": 5, "dry_run": True},
    )
    assert exec_res.status_code in (200, 400)
    if exec_res.status_code == 200:
        assert exec_res.json()["order"]["mode"] == "DRY_RUN"
    else:
        assert "HOLD" in exec_res.json()["detail"]

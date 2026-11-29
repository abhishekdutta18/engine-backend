"""Tests for Multi-Timeframe Confluence and Paper Trade Journal."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from app.models.decision import combine_timeframe_decisions
from tests.conftest import make_synthetic_ohlcv
from tests.test_api_endpoints import _build_test_client


def test_combine_timeframe_decisions_consensus() -> None:
    per_tf = {
        "15m": {"action": "BUY", "z_score": 0.30, "position_size_pct": 20.0, "entry_price": 100.0, "stop_loss": 97.0, "target_price": 106.0, "risk_reward": 2.0},
        "1h": {"action": "STRONG BUY", "z_score": 0.50, "position_size_pct": 30.0, "entry_price": 100.0, "stop_loss": 97.0, "target_price": 106.0, "risk_reward": 2.0},
        "1d": {"action": "BUY", "z_score": 0.42, "position_size_pct": 25.0, "entry_price": 100.0, "stop_loss": 96.0, "target_price": 108.0, "risk_reward": 2.0},
    }
    res = combine_timeframe_decisions(per_tf)
    assert res["consensus_action"] == "STRONG BUY"
    assert res["alignment_pct"] == 100
    assert res["consensus_z_score"] > 0.40


def test_confluence_and_journal_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    df = make_synthetic_ohlcv(140, seed=7)
    today_iso = datetime.now(timezone.utc).date().isoformat()
    for tf in ("15m", "1h", "1d"):
        bars = [
            {
                "symbol": "CONF",
                "ts": today_iso if (tf == "1d" and idx == len(df) - 1) else str(r["ts"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
            for idx, (_, r) in enumerate(df.iterrows())
        ]
        assert client.post("/feed", json={"bars": bars, "timeframe": tf}).status_code == 200

    conf = client.post("/decision/confluence", json={"symbol": "CONF", "horizon": 5, "timeframes": ["15m", "1h", "1d"]})
    assert conf.status_code == 200
    cbody = conf.json()
    assert cbody["consensus_action"] in {"STRONG BUY", "BUY", "HOLD", "REDUCE", "SELL"}
    assert set(cbody["timeframes"].keys()) == {"15m", "1h", "1d"}

    last_high = float(df["high"].iloc[-1])
    last_low = float(df["low"].iloc[-1])
    last_close = float(df["close"].iloc[-1])

    # Log a BUY trade whose target is already below latest high -> reconciles as TARGET_HIT
    t1 = client.post(
        "/journal/trade",
        json={
            "symbol": "CONF",
            "timeframe": "1d",
            "horizon": 5,
            "action": "BUY",
            "entry_price": round(last_close * 0.95, 2),
            "stop_loss": round(last_low * 0.5, 2),
            "target_price": round(last_high * 0.99, 2),
            "position_size_pct": 15.0,
            "confidence_pct": 60,
            "z_score": 0.4,
        },
    )
    assert t1.status_code == 200

    # Same-day bar holds pre-entry prices, so it must not close the trade (no look-ahead)
    early = client.post("/journal/reconcile", json={"symbol": "CONF"}).json()
    assert early["reconciled_now"] == 0

    # The next session trades through the target -> TARGET_HIT
    next_day = (date.fromisoformat(today_iso[:10]) + timedelta(days=1)).isoformat()
    next_bar = {
        "symbol": "CONF",
        "ts": next_day,
        "open": last_close,
        "high": round(last_high * 1.05, 2),
        "low": last_close,
        "close": last_close,
        "volume": 1000.0,
    }
    assert client.post("/feed", json={"bars": [next_bar], "timeframe": "1d"}).status_code == 200

    rec = client.post("/journal/reconcile", json={"symbol": "CONF"})
    assert rec.status_code == 200
    rbody = rec.json()
    assert rbody["reconciled_now"] == 1
    assert rbody["summary"]["target_hits"] == 1
    assert rbody["summary"]["win_rate_pct"] == 100.0


def test_sell_decision_stop_loss_above_entry_and_sl_hit() -> None:
    from app.models.decision import evaluate_decision

    sell = evaluate_decision(
        mean=-0.02,
        variance=0.0004,
        last_close=100.0,
        var_95=0.03,
        cvar_95=0.04,
    )
    assert sell["action"] == "SELL"
    assert sell["stop_loss"] > sell["entry_price"]
    assert sell["target_price"] < sell["entry_price"]
    assert sell["position_size_pct"] == 0.0

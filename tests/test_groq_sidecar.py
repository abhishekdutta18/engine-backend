"""Tests for Asynchronous GroqCloud LLM Sidecar, TTL decay, anti-leakage, and veto gate."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.models.decision import evaluate_decision
from app.models.llm_worker import compute_decayed_llm_signal
from tests.test_api_endpoints import _build_test_client


def test_llm_ttl_decay_and_anti_leakage() -> None:
    now = datetime(2026, 11, 29, 8, 0, 0, tzinfo=timezone.utc)
    rec = {
        "symbol": "NSE_EQ|INE002A01018",
        "model": "openai/gpt-oss-20b",
        "signal_value": 0.8,
        "veto_flag": 0,
        "confidence": 0.9,
        "rationale": "Strong earnings beat",
        "ingested_at": (now - timedelta(hours=1)).isoformat(),
        "ttl_expiry": (now + timedelta(hours=3)).isoformat(),
    }
    sig, veto, meta = compute_decayed_llm_signal(rec, as_of_utc=now)
    assert 0.0 < sig < 0.8
    assert veto is False
    assert meta is not None

    # Before ingested_at -> strict anti-leakage returns (0.0, False)
    sig_pre, veto_pre, _ = compute_decayed_llm_signal(rec, as_of_utc=now - timedelta(hours=2))
    assert sig_pre == 0.0 and veto_pre is False

    # Past ttl_expiry -> fail open to (0.0, False)
    sig_exp, veto_exp, _ = compute_decayed_llm_signal(rec, as_of_utc=now + timedelta(hours=4))
    assert sig_exp == 0.0 and veto_exp is False


def test_decision_engine_llm_veto_and_modulation() -> None:
    vetoed = evaluate_decision(
        mean=0.02, variance=0.0004, last_close=100.0, var_95=0.02, cvar_95=0.03, llm_signal=-0.9, llm_veto=True
    )
    assert vetoed["action"] == "HOLD"
    assert vetoed["position_size_pct"] == 0.0
    assert any("Groq LLM Regime Veto" in r for r in vetoed["rationale"])

    boosted = evaluate_decision(
        mean=0.02, variance=0.0004, last_close=100.0, var_95=0.02, cvar_95=0.03, llm_signal=0.8, llm_veto=False
    )
    assert boosted["action"] == "STRONG BUY"
    assert boosted["position_size_pct"] > 0.0


def test_llm_score_and_fail_open_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    # Without GROQ_API_KEY configured, sidecar fails open cleanly to neutral (0.0, veto=False)
    res = client.post(
        "/llm/score",
        json={"symbol": "BTC-USD", "text": "Bitcoin ETF inflows hit weekly record"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["signal_value"] == 0.0
    assert body["veto_flag"] == 0

    with patch(
        "app.models.llm_worker.GroqRegimeSidecar.score_text",
        new=AsyncMock(
            return_value={
                "symbol": "BTC-USD",
                "published_at": "2026-11-29T01:00:00+00:00",
                "ingested_at": "2026-11-29T01:00:05+00:00",
                "scored_at": "2026-11-29T01:00:06+00:00",
                "model": "openai/gpt-oss-120b",
                "signal_value": -0.95,
                "veto_flag": True,
                "confidence": 0.95,
                "rationale": "Major exchange halt",
                "ttl_expiry": "2099-01-01T00:00:00+00:00",
            }
        ),
    ):
        res2 = client.post(
            "/llm/score",
            json={"symbol": "BTC-USD", "text": "Major exchange halts withdrawals", "deep_reasoning": True},
        )
        assert res2.status_code == 200
        assert res2.json()["veto_flag"] == 1

    sigs = client.get("/llm/signals", params={"symbol": "BTC-USD"})
    assert sigs.status_code == 200
    assert sigs.json()["active"]["veto_flag"] is True

"""Unit and integration tests for the 5 quantitative engine improvements."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from app.data.features import FEATURE_COLUMNS, build_stationary_features
from app.data.upstox_feed import UpstoxFeedClient
from app.models.bayesian_model import BayesianReturnModel
from app.models.decision import evaluate_decision
from tests.conftest import make_synthetic_ohlcv
from tests.test_api_endpoints import _build_test_client


def _make_jwt(exp_ts: float) -> str:
    hdr = base64.urlsafe_b64encode(json.dumps({"alg": "HS256"}).encode()).decode().rstrip("=")
    pld = base64.urlsafe_b64encode(json.dumps({"exp": exp_ts}).encode()).decode().rstrip("=")
    return f"{hdr}.{pld}.sig"


def test_upstox_token_expiry_monitor() -> None:
    unconf = UpstoxFeedClient(access_token=None).inspect_token_status()
    assert unconf["configured"] is False
    assert unconf["expired"] is True

    expired = UpstoxFeedClient(access_token=_make_jwt(time.time() - 600)).inspect_token_status()
    assert expired["configured"] is True
    assert expired["expired"] is True

    expiring = UpstoxFeedClient(access_token=_make_jwt(time.time() + 1800)).inspect_token_status(warn_hours=2.0)
    assert expiring["expired"] is False
    assert expiring["expiring_soon"] is True

    valid = UpstoxFeedClient(access_token=_make_jwt(time.time() + 18000)).inspect_token_status(warn_hours=2.0)
    assert valid["expired"] is False
    assert valid["expiring_soon"] is False
    assert valid["hours_remaining"] > 4.0


def test_bayesian_pca_orthogonalization_preserves_attributions() -> None:
    df = make_synthetic_ohlcv(180, seed=11)
    feat = build_stationary_features(df, horizon=1)
    train = feat.dropna(subset=["target_return"])
    model = BayesianReturnModel(use_pca=True, pca_variance=0.95)
    metrics = model.fit(train)
    assert 1 <= metrics["n_components"] <= len(FEATURE_COLUMNS)
    pred = model.predict_row(feat.iloc[-1])
    assert set(pred.attributions.keys()) == set(FEATURE_COLUMNS)


def test_decision_engine_fno_confirmation() -> None:
    bull = evaluate_decision(
        mean=0.018,
        variance=0.0004,
        last_close=100.0,
        var_95=0.03,
        cvar_95=0.04,
        pcr_oi=1.40,
        max_pain=105.0,
        atm_implied_move_pct=0.02,
    )
    assert bull["action"] == "STRONG BUY"
    assert bull["fno_context"]["pcr_oi"] == 1.4
    assert any("F&O confirmation" in r for r in bull["rationale"])

    cautious = evaluate_decision(
        mean=0.018,
        variance=0.0004,
        last_close=100.0,
        var_95=0.03,
        cvar_95=0.04,
        pcr_oi=0.60,
        max_pain=95.0,
    )
    assert cautious["position_size_pct"] <= bull["position_size_pct"]
    assert any("F&O caution" in r for r in cautious["rationale"])


def test_screen_sync_and_token_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    for sym, seed in [("ALPHA", 1), ("BETA", 2)]:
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
        res = client.post("/feed", json={"bars": bars})
        assert res.status_code == 200

    tok_res = client.get("/token-status")
    assert tok_res.status_code == 200
    assert tok_res.json()["configured"] is False

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert "upstox_token_status" in health_res.json()

    scr = client.post("/screen", json={"symbols": ["ALPHA", "BETA"], "horizon": 5, "top_n": 2})
    assert scr.status_code == 200
    body = scr.json()
    assert body["scanned"] == 2
    assert len(body["results"]) == 2

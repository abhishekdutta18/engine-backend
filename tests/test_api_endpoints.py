"""FastAPI integration tests for legacy and quantitative endpoints."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import app.main as main_mod
from app.config import Settings
from app.service import EngineService
from tests.conftest import make_synthetic_ohlcv

TEST_API_KEY = "test-engine-key"


def _build_test_client(
    tmp_path: Path,
    api_key: str | None = TEST_API_KEY,
    send_key: bool = True,
    **overrides: Any,
) -> TestClient:
    """Build an isolated TestClient; sends X-API-Key by default when an api_key is configured."""
    settings = Settings(
        db_path=tmp_path / "test_engine.db",
        upstox_access_token=None,
        enable_upstox_ws=False,
        upstox_ws_instruments=(),
        api_key=api_key,
        enable_timesfm=False,
        timesfm_model_id="google/timesfm-2.5-200m-pytorch",
        timesfm_max_context=512,
        timesfm_max_horizon=64,
        cpu_threads=4,
        buffer_train_threshold=500,
        drift_psi_threshold=0.20,
        drift_ks_alpha=0.01,
        default_horizon_days=1,
        risk_aversion=2.5,
        max_position_weight=0.5,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    if overrides:
        settings = dataclasses.replace(settings, **overrides)
    svc = EngineService(settings=settings)
    if hasattr(main_mod.get_service, "cache_clear"):
        main_mod.get_service.cache_clear()
    main_mod.app.dependency_overrides = {}
    main_mod.get_service = lambda: svc  # type: ignore[assignment]
    headers = {"X-API-Key": api_key} if (api_key and send_key) else {}
    return TestClient(main_mod.app, headers=headers)


def test_legacy_and_quant_api_flow(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # 1. Legacy endpoints, UI, & instruments search preserved
    assert client.get("/").json() == {"message": "working"}
    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "BlogsPro Quantitative Stock Engine" in ui_resp.text
    inst_resp = client.get("/instruments?q=RELIANCE")
    assert inst_resp.status_code == 200
    assert inst_resp.json()["total"] >= 1
    static_resp = client.get("/static/chart-engine/index.js")
    assert static_resp.status_code == 200
    assert "renderChart" in static_resp.text
    legacy = client.post("/predict", json={"x1": 1.0, "x2": 2.0, "x3": 3.0})
    assert legacy.status_code == 200
    assert legacy.json()["mean"] == 6.0

    # 2. Ingest two symbols via /feed
    bars_a = make_synthetic_ohlcv(n=200, seed=10).assign(symbol="NSE_EQ|TESTA").to_dict("records")
    bars_b = make_synthetic_ohlcv(n=200, seed=20).assign(symbol="NSE_EQ|TESTB").to_dict("records")
    feed_resp = client.post("/feed", json={"bars": bars_a + bars_b})
    assert feed_resp.status_code == 200
    assert feed_resp.json()["ingested"]["NSE_EQ|TESTA"] == 200

    # 3. Train & Predict stock
    train_resp = client.post("/train", json={"symbol": "NSE_EQ|TESTA", "horizon": 1, "force": True})
    assert train_resp.status_code == 200
    assert train_resp.json()["status"] == "trained"

    pred_resp = client.post("/predict", json={"symbol": "NSE_EQ|TESTA", "horizon": 5, "timeframe": "1d"})
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["variance"] > 0
    assert body["attributions"] is not None
    assert "ret_1d" in body["attributions"]
    assert len(body["forecast_path"]) == 5

    # 4. Optimize portfolio & Run backtest
    opt_resp = client.post("/optimize", json={"symbols": ["NSE_EQ|TESTA", "NSE_EQ|TESTB"], "max_weight": 0.6})
    assert opt_resp.status_code == 200
    assert opt_resp.json()["total_allocation"] <= 1.000001

    bt_resp = client.post("/backtest", json={"symbol": "NSE_EQ|TESTA", "horizon": 1, "train_window": 100})
    assert bt_resp.status_code == 200
    assert bt_resp.json()["n_steps"] > 0

    # 5. Train second version and test /rollback
    train2 = client.post("/train", json={"symbol": "NSE_EQ|TESTA", "horizon": 1, "force": True})
    assert train2.status_code == 200
    rb_resp = client.post("/rollback", json={"symbol": "NSE_EQ|TESTA", "horizon": 1})
    assert rb_resp.status_code == 200
    assert rb_resp.json()["status"] == "rolled_back"

    cs_resp = client.get("/chart-spec?symbol=NSE_EQ|TESTA&kind=candlestick")
    assert cs_resp.status_code == 200
    assert cs_resp.json()["type"] == "candlestick"

    dec_resp = client.post("/decision", json={"symbol": "NSE_EQ|TESTA", "horizon": 5})
    assert dec_resp.status_code == 200
    assert dec_resp.json()["action"] in {"STRONG BUY", "BUY", "HOLD", "REDUCE", "SELL"}

"""Regression tests for the principal-engineer audit fixes (security, veto, execution, math, backtest)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.main as main_mod
from app.backtest.walk_forward import net_log_return, run_walk_forward_backtest
from app.data.features import build_stationary_features
from app.data.timeframes import bars_per_year
from app.models.bayesian_model import BayesianReturnModel
from app.models.ensemble import combine_forecasts
from app.models.llm_worker import compute_decayed_llm_signal
from app.models.timesfm_forecaster import TimesFMForecaster
from app.models.volatility import VolatilityEstimate
from app.schemas import AutopilotPortfolioRequest
from tests.conftest import make_synthetic_ohlcv
from tests.test_api_endpoints import TEST_API_KEY, _build_test_client

SYM = "AUDIT_SYM"
LIMIT_ORDER = {
    "instrument_token": "NSE_EQ|INE002A01018",
    "transaction_type": "BUY",
    "quantity": 1,
    "order_type": "LIMIT",
    "price": 1400.0,
    "product": "I",
}


def _bars_payload(symbol: str, n: int = 160, seed: int = 7) -> list[dict[str, Any]]:
    df = make_synthetic_ohlcv(n, seed=seed)
    return [
        {
            "symbol": symbol,
            "ts": str(r["ts"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for _, r in df.iterrows()
    ]


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _save_signal(svc: Any, symbol: str, ingested: datetime, veto: bool, value: float, hours: float = 4.0) -> None:
    svc.storage.save_llm_signal(
        symbol=symbol,
        published_at=_iso(ingested),
        ingested_at=_iso(ingested),
        scored_at=_iso(ingested),
        model="openai/gpt-oss-120b",
        signal_value=value,
        veto_flag=veto,
        confidence=0.9,
        rationale="exchange halt" if veto else "benign headline",
        ttl_expiry=_iso(ingested + timedelta(hours=hours)),
    )


# 1. Authentication ---------------------------------------------------------------------------------


def test_protected_routes_return_401_without_key(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, api_key=TEST_API_KEY, send_key=False)
    assert client.post("/llm/score", json={"symbol": "BTC-USD", "text": "ETF inflows"}).status_code == 401
    assert client.post("/feed", json={"bars": []}).status_code == 401
    assert client.post("/algo/order", json={**LIMIT_ORDER, "dry_run": True}).status_code == 401
    assert client.get("/algo/account").status_code == 401
    assert client.get("/llm/signals").status_code == 401
    assert client.post("/algo/kill-switch", json={}).status_code == 401

    wrong = client.post("/feed", json={"bars": []}, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    bearer = client.post("/feed", json={"bars": []}, headers={"Authorization": f"Bearer {TEST_API_KEY}"})
    assert bearer.status_code == 200

    # Public read-only surface stays open
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ui").status_code == 200
    assert client.get("/instruments", params={"q": "RELIANCE"}).status_code == 200


def test_execution_routes_blocked_503_when_key_unset(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, api_key=None)
    assert client.post("/algo/order", json={**LIMIT_ORDER, "dry_run": True}).status_code == 503
    assert client.post(
        "/algo/execute-decision", json={"symbol": SYM, "capital_inr": 1000.0}
    ).status_code == 503
    assert client.delete("/algo/order/ABC123").status_code == 503
    assert client.post("/llm/score", json={"symbol": "BTC-USD", "text": "ETF inflows"}).status_code == 503


def test_value_errors_map_to_400(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    hold = client.post(
        "/journal/trade",
        json={"symbol": SYM, "action": "HOLD", "entry_price": 100.0, "stop_loss": 95.0, "target_price": 110.0},
    )
    assert hold.status_code == 400
    with patch("app.service.EngineService.run_autopilot_cycle", side_effect=ValueError("bad cycle")):
        assert client.post("/autopilot/run", json={}).status_code == 400


# 2. Groq veto integrity ----------------------------------------------------------------------------


def test_newer_benign_signal_never_cancels_active_veto(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    svc = main_mod.get_service()
    t0 = datetime.now(timezone.utc) - timedelta(minutes=30)
    _save_signal(svc, SYM, t0, veto=True, value=-0.9)
    _save_signal(svc, SYM, t0 + timedelta(minutes=10), veto=False, value=0.7)

    rec = svc.storage.load_active_llm_signal(SYM)
    assert rec is not None
    _, veto, meta = compute_decayed_llm_signal(rec)
    assert veto is True
    assert meta is not None and meta["veto_flag"] is True

    assert client.post("/feed", json={"bars": _bars_payload(SYM)}).status_code == 200
    pred = client.post("/predict", json={"symbol": SYM, "horizon": 5})
    assert pred.status_code == 200
    decision = pred.json()["decision"]
    assert decision["action"] == "HOLD"
    assert decision["llm_context"]["veto_flag"] is True

    screen = client.post("/screen", json={"symbols": [SYM], "horizon": 5})
    assert screen.status_code == 200
    row = screen.json()["results"][0]
    assert row["action"] == "HOLD" and row["llm_veto"] is True

    run = client.post("/autopilot/run", json={"symbols": [SYM], "timeframe": "1d", "horizon": 5})
    assert run.status_code == 200
    assert run.json()["opened_now"] == 0


def test_failed_groq_score_is_not_persisted(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    res = client.post("/llm/score", json={"symbol": "BTC-USD", "text": "Bitcoin ETF inflows hit record"})
    assert res.status_code == 200
    assert res.json()["persisted"] is False
    assert client.get("/llm/signals").json()["signals"] == []


# 3. Live order idempotency & kill switch -----------------------------------------------------------


def test_duplicate_idempotency_key_and_kill_switch(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, algo_live_trading=True)
    live = {**LIMIT_ORDER, "dry_run": False, "confirm_live": True, "idempotency_key": "order-0001"}
    broker_ok = {"status": "success", "data": {"order_ids": ["250101000001"]}}
    with patch("app.data.upstox_feed.UpstoxFeedClient.place_order_v3", return_value=broker_ok) as place:
        first = client.post("/algo/order", json=live)
        assert first.status_code == 200, first.text
        assert first.json()["mode"] == "LIVE"

        dup = client.post("/algo/order", json=live)
        assert dup.status_code == 409
        assert place.call_count == 1

        halt = client.post("/algo/kill-switch", json={"halted": True})
        assert halt.status_code == 200
        assert halt.json()["trading_halted"] is True

        blocked = client.post("/algo/order", json={**live, "idempotency_key": "order-0002"})
        assert blocked.status_code == 423
        assert place.call_count == 1

    assert client.get("/algo/account").json()["trading_halted"] is True


# 4. Variance math ----------------------------------------------------------------------------------


class _FakeTimesFM:
    """Deterministic stand-in returning a constant per-step 80% band of +/-1%."""

    def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        quant = np.zeros((1, horizon, 10))
        quant[0, :, 1] = -0.01
        quant[0, :, 9] = 0.01
        return np.zeros((1, horizon)), quant


def test_timesfm_variance_scales_linearly_with_horizon() -> None:
    fc = TimesFMForecaster(enabled=True)
    fc._model = _FakeTimesFM()
    history = np.random.default_rng(1).normal(0.0, 0.01, 200)
    var_1 = fc.forecast_returns(history, horizon=1).variance
    var_4 = fc.forecast_returns(history, horizon=4).variance
    assert var_4 == pytest.approx(4.0 * var_1, rel=1e-9)


def test_bayesian_epistemic_variance_not_double_counted(sample_ohlcv: pd.DataFrame) -> None:
    feat = build_stationary_features(sample_ohlcv, horizon=1).dropna(subset=["target_return"])
    model = BayesianReturnModel()
    model.fit(feat)
    pred = model.predict_row(feat.iloc[-1])
    noise_var = 1.0 / model.model.alpha_
    assert pred.epistemic_variance == pytest.approx(max(pred.variance - noise_var, 1e-10), rel=1e-6)
    assert pred.epistemic_variance < pred.variance

    vol = VolatilityEstimate(variance=0.0002, std_dev=float(np.sqrt(0.0002)), method="garch", var_95=0.02, cvar_95=0.03)
    combined = combine_forecasts(pred, vol)
    assert combined.variance == pytest.approx(pred.epistemic_variance + vol.variance, rel=1e-9)


# 5. Walk-forward backtest --------------------------------------------------------------------------


def test_net_log_return_uses_simple_return_compounding() -> None:
    assert net_log_return(1.0, np.log(1.10), 0.0, 0.0) == pytest.approx(np.log(1.10))
    assert net_log_return(0.5, np.log(1.10), 0.0, 0.0) == pytest.approx(np.log1p(0.05))
    assert net_log_return(1.0, np.log(0.01), 1.0, 0.5) == pytest.approx(np.log1p(-0.9999))


def test_walk_forward_evaluates_every_bar_with_timeframe_annualisation(sample_ohlcv: pd.DataFrame) -> None:
    res = run_walk_forward_backtest(sample_ohlcv, horizon=1, train_window=60, step_size=5, cost_bps=15.0)
    feat_ts = build_stationary_features(sample_ohlcv, horizon=1)["ts"].astype(str).tolist()
    eval_ts = [pt["ts"] for pt in res["equity_curve"]]
    first = feat_ts.index(eval_ts[0])
    assert eval_ts == feat_ts[first : first + len(eval_ts)]
    assert res["n_steps"] == len(eval_ts)
    assert res["periods_per_year"] == 252.0
    assert res["cumulative_return"] == pytest.approx(res["equity_curve"][-1]["equity"] - 1.0)

    crypto = run_walk_forward_backtest(
        sample_ohlcv, horizon=2, train_window=60, step_size=5, timeframe="1h", is_crypto=True
    )
    assert crypto["periods_per_year"] == pytest.approx(8760.0 / 2)
    assert bars_per_year("15m", is_crypto=False) == pytest.approx(252 * 25)


# 6. Currency conversion & paper reconciliation -----------------------------------------------------


def test_portfolio_converts_usd_legs_and_skips_non_buy_actions(tmp_path: Path) -> None:
    _build_test_client(tmp_path, usd_inr_rate=85.0)
    svc = main_mod.get_service()
    decisions = {
        "BTC-USD": {"action": "BUY", "entry_price": 60000.0},
        "ETH-USD": {"action": "HOLD", "entry_price": 3000.0},
    }

    def _fake_decision(symbol: str, **_: Any) -> dict[str, Any]:
        base = decisions[symbol]
        px = base["entry_price"]
        return {**base, "stop_loss": px * 0.95, "target_price": px * 1.1, "confidence_pct": 60, "z_score": 0.5}

    with (
        patch.object(svc, "optimize", return_value={"weights": {"BTC-USD": 0.5, "ETH-USD": 0.5}}),
        patch.object(svc, "make_decision", side_effect=_fake_decision),
    ):
        out = svc.build_autonomous_portfolio(
            AutopilotPortfolioRequest(budget_inr=1_000_000.0, equity_split=1.0, market="crypto", symbols=["BTC-USD", "ETH-USD"])
        )

    legs = {leg["symbol"]: leg for leg in out["equity_legs"]}
    assert "ETH-USD" not in legs
    btc = legs["BTC-USD"]
    assert btc["currency"] == "USD"
    assert btc["quantity"] == pytest.approx(500_000.0 / (60000.0 * 85.0), rel=1e-4)
    assert btc["allocated_inr"] == pytest.approx(500_000.0, rel=1e-3)
    trade = svc.storage.list_paper_trades(status="OPEN")[0]
    assert trade["currency"] == "USD"


def test_reconcile_ignores_pre_entry_same_day_bar_and_fills_gap_down(tmp_path: Path) -> None:
    _build_test_client(tmp_path)
    svc = main_mod.get_service()
    today = datetime.now(timezone.utc).date()
    tomorrow = today + timedelta(days=1)
    trade = svc.storage.log_paper_trade(
        symbol=SYM, timeframe="1d", horizon=1, action="BUY", entry_price=100.0, stop_loss=95.0,
        target_price=110.0, position_size_pct=10.0, confidence_pct=60, z_score=0.5,
    )
    same_day = pd.DataFrame([{"ts": today.isoformat(), "open": 99.0, "high": 101.0, "low": 90.0, "close": 100.0, "volume": 1.0}])
    svc.storage.upsert_bars(SYM, same_day, source="test")
    svc.reconcile_paper_trades()
    assert svc.storage.list_paper_trades(status="OPEN")[0]["id"] == trade["id"]

    gap = pd.DataFrame([{"ts": tomorrow.isoformat(), "open": 90.0, "high": 92.0, "low": 88.0, "close": 91.0, "volume": 1.0}])
    svc.storage.upsert_bars(SYM, gap, source="test")
    svc.reconcile_paper_trades()
    closed = svc.storage.list_paper_trades(status="SL_HIT")[0]
    assert closed["exit_price"] == pytest.approx(90.0)
    round_trip_pct = (svc.settings.transaction_cost_bps + svc.settings.slippage_bps) / 100.0
    assert closed["realized_return_pct"] == pytest.approx(-10.0 - round_trip_pct, abs=0.01)


# 7. Upstox order routes refuse crypto instruments ------------------------------------------------


@pytest.mark.parametrize("symbol", ["BTC-USD", "ETH-USD", "BTC-26MAR27-60000-C"])
def test_upstox_order_routes_reject_crypto_before_sizing(tmp_path: Path, symbol: str) -> None:
    client = _build_test_client(tmp_path)
    with patch("app.service.EngineService.make_decision") as make_decision:
        res = client.post("/algo/execute-decision", json={"symbol": symbol, "capital_inr": 50000, "dry_run": True})
    assert res.status_code == 400
    assert "Upstox" in res.json()["detail"]
    # Rejected up front: no decision is computed, so no USD price is ever sized against an INR budget
    make_decision.assert_not_called()

    order = client.post("/algo/order", json={**LIMIT_ORDER, "instrument_token": symbol, "dry_run": True})
    assert order.status_code == 400
    assert "Upstox" in order.json()["detail"]

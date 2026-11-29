"""ENGINE_AUTH_MODE=prototype: keyless analysis/paper flows, key still required where money or broker data is involved."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import load_settings
from tests.test_api_endpoints import TEST_API_KEY, _build_test_client
from tests.test_audit_fixes import LIMIT_ORDER, _bars_payload

SYM = "PROTO_SYM"
KEY_HEADER = {"X-API-Key": TEST_API_KEY}


def _prototype_client(tmp_path: Path):
    # Key configured on the server, but the browser sends none — the prototype-stage UI
    return _build_test_client(tmp_path, send_key=False, auth_mode="prototype")


def test_prototype_mode_opens_analysis_and_paper_routes_without_key(tmp_path: Path) -> None:
    client = _prototype_client(tmp_path)

    assert client.post("/feed", json={"bars": _bars_payload(SYM), "timeframe": "1d"}).status_code == 200
    assert client.post("/predict", json={"symbol": SYM, "horizon": 1}).status_code == 200
    assert client.post("/screen", json={"symbols": [SYM], "horizon": 1}).status_code == 200
    assert client.post("/journal/reconcile", json={}).status_code == 200
    assert client.get("/llm/signals").status_code == 200
    assert client.post("/llm/score", json={"symbol": SYM, "text": "Quarterly results beat estimates"}).status_code == 200

    dry = client.post("/algo/execute-decision", json={"symbol": SYM, "capital_inr": 50000, "dry_run": True})
    assert dry.status_code == 200, dry.text
    assert client.post("/algo/order", json={**LIMIT_ORDER, "dry_run": True}).status_code == 200

    health = client.get("/health").json()
    assert health["auth_mode"] == "prototype"


def test_prototype_mode_still_requires_key_for_live_orders_cancels_kill_switch_and_account(tmp_path: Path) -> None:
    client = _prototype_client(tmp_path)
    live_order = {**LIMIT_ORDER, "dry_run": False, "confirm_live": True, "idempotency_key": "proto-0001"}
    live_decision = {"symbol": SYM, "capital_inr": 50000, "dry_run": False, "confirm_live": True}

    assert client.post("/algo/order", json=live_order).status_code == 401
    assert client.post("/algo/execute-decision", json=live_decision).status_code == 401
    assert client.delete("/algo/order/250101000001").status_code == 401
    assert client.post("/algo/kill-switch", json={"halted": True}).status_code == 401
    assert client.get("/algo/account").status_code == 401

    # With the key, auth passes; the order is then refused by the separate live-trading gate (off here)
    keyed = client.post("/algo/order", json=live_order, headers=KEY_HEADER)
    assert keyed.status_code not in (401, 503)
    assert client.post("/algo/kill-switch", json={"halted": False}, headers=KEY_HEADER).status_code == 200


def test_strict_mode_is_default_and_still_rejects_keyless_dry_runs(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, send_key=False)
    assert client.get("/health").json()["auth_mode"] == "strict"
    assert client.post("/predict", json={"symbol": SYM, "horizon": 1}).status_code == 401
    assert client.post("/algo/order", json={**LIMIT_ORDER, "dry_run": True}).status_code == 401


def test_invalid_auth_mode_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_AUTH_MODE", "open")
    with pytest.raises(ValueError, match="ENGINE_AUTH_MODE"):
        load_settings()

"""POST /portfolio/plan: paper-mode planning from the live regime state, with overrides, key-protected."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("cvxpy")

from app.optimizer.paper import resolve_regime, run_paper_plan
from app.optimizer.schemas import PlanRequest
from tests.test_api_endpoints import _build_test_client

EQUITY = 20_000_000.0
DAILY_VAR = (0.20 / math.sqrt(252)) ** 2
TODAY = date(2025, 6, 2)


def _body(**kw: Any) -> dict[str, Any]:
    body = {
        "equity": EQUITY,
        "candidates": [
            {"key": "NIFTYFUT", "kind": "future", "underlying": "NIFTY", "price": 24_000.0, "lot_size": 75,
             "cost_rate": 0.0002, "margin_per_unit": 200_000.0},
            {"key": "NIFTYBEES", "kind": "index", "underlying": "NIFTY", "price": 250.0, "cost_rate": 0.001,
             "current_units": 10_000},
        ],
        "expected_returns": {"NIFTY": 0.05},
        "covariance": {"symbols": ["NIFTY"], "matrix": [[DAILY_VAR]]},
        "usable_stressed_margin": 1_000_000.0,
        "stress_loss_max": 1.0,
        "corridor": [0.85, 1.15],
        "breadth": 0.1,
        "vts": 0.02,
    }
    body.update(kw)
    return body


def _live(status: str = "ok", corridor=(0.40, 0.80)) -> dict[str, Any]:
    return {"status": status, "as_of": "2025-05-30", "freshness": {"age_business_days": 5 if status == "stale" else 0},
            "breadth": {"breadth": 0.3}, "term_structure": {"vts": -0.01},
            "regime": {"name": "stress_warning", "corridor": list(corridor)}}


# --- service -------------------------------------------------------------------------------------

def test_overrides_alone_produce_a_paper_plan_in_whole_lots_and_shares() -> None:
    out = run_paper_plan(PlanRequest(**_body()), None, TODAY)
    assert out["mode"] == "paper" and out["regime"]["source"] == "override"
    assert out["integer"]["status"] == "ok"
    assert float(out["integer"]["units"]["NIFTYFUT"]).is_integer()
    units = {o["key"]: o["unit"] for o in out["orders"]}
    assert units.get("NIFTYFUT") == "lots" and units.get("NIFTYBEES", "shares") == "shares"
    assert all(o["side"] in ("BUY", "SELL") and o["quantity"] > 0 for o in out["orders"])


def test_live_regime_fills_what_the_request_leaves_out_and_flags_staleness() -> None:
    req = PlanRequest(**_body(corridor=None, breadth=None, vts=None))
    ctx = resolve_regime(req, _live("stale"))
    assert ctx.corridor == (0.40, 0.80) and ctx.breadth == 0.3 and ctx.vts == -0.01
    assert ctx.source == "live" and any("stale" in a for a in ctx.alerts)


def test_request_overrides_win_over_the_live_regime() -> None:
    ctx = resolve_regime(PlanRequest(**_body(breadth=None, vts=None)), _live())
    assert ctx.corridor == (0.85, 1.15) and ctx.breadth == 0.3 and ctx.source == "mixed"


def test_missing_regime_without_overrides_is_rejected() -> None:
    req = PlanRequest(**_body(corridor=None))
    with pytest.raises(ValueError, match="regime state unavailable"):
        run_paper_plan(req, {"status": "insufficient_data"}, TODAY)


def test_exact_tax_lots_flow_through_to_the_integer_plan() -> None:
    body = _body(
        candidates=[{"key": "INFY", "kind": "delivery", "underlying": "INFY", "price": 2_000.0, "cost_rate": 0.001,
                     "current_units": 2_000}],
        expected_returns={"INFY": 0.0}, covariance={"symbols": ["INFY"], "matrix": [[DAILY_VAR]]},
        usable_stressed_margin=None, corridor=[0.0, 0.15], regime_confirmed=True,
        tax_lots=[{"symbol": "INFY", "qty": 2_000, "cost": 1_500.0, "acquired": "2025-01-10"}], sale_date="2025-06-02",
    )
    out = run_paper_plan(PlanRequest(**body), None, TODAY)
    assert out["integer"]["tax"]["exact"]
    assert out["integer"]["tax"]["rupees"] > 0  # short-term gain on the shares sold to get under 15% delta
    assert out["orders"] and out["orders"][0]["side"] == "SELL"


# --- API -----------------------------------------------------------------------------------------

def test_plan_endpoint_requires_the_private_key(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, send_key=False)
    assert client.post("/portfolio/plan", json=_body()).status_code == 401


def test_plan_endpoint_returns_a_paper_plan(tmp_path: Path) -> None:
    resp = _build_test_client(tmp_path).post("/portfolio/plan", json=_body())
    assert resp.status_code == 200, resp.text
    assert resp.json()["integer"]["units"]["NIFTYFUT"] == 2.0  # margin allows 2.33 lots


@pytest.mark.parametrize("patch", [
    {"covariance": {"symbols": ["NIFTY"], "matrix": [[1.0, 0.0]]}},  # not square
    {"candidates": [{"key": "P", "kind": "option", "underlying": "NIFTY", "price": 24_000.0, "lot_size": 75,
                     "cost_rate": 0.0}]},  # option without strike / expiry / iv
    {"stress_policy": "yolo"},
])
def test_plan_endpoint_rejects_malformed_requests(tmp_path: Path, patch: dict[str, Any]) -> None:
    assert _build_test_client(tmp_path).post("/portfolio/plan", json=_body(**patch)).status_code == 422


def test_plan_endpoint_needs_overrides_when_no_regime_history_is_stored(tmp_path: Path) -> None:
    resp = _build_test_client(tmp_path).post("/portfolio/plan", json=_body(corridor=None, breadth=None))
    assert resp.status_code == 422
    assert "corridor and breadth" in resp.json()["detail"]

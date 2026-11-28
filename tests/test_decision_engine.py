"""Tests for the quantitative Decision Engine."""

from __future__ import annotations

from app.models.decision import evaluate_decision


def test_decision_engine_buy_hold_sell_gates() -> None:
    # Strong positive edge clearing cost
    buy = evaluate_decision(
        mean=0.02, variance=0.0004, last_close=1000.0, var_95=0.02, cvar_95=0.03, cost_bps=15.0, max_weight=0.35
    )
    assert buy["action"] == "STRONG BUY"
    assert 0.0 < buy["position_size_pct"] <= 35.0
    assert buy["stop_loss"] < buy["entry_price"] < buy["target_price"]

    # Tiny signal inside transaction cost band -> HOLD
    hold = evaluate_decision(
        mean=0.0005, variance=0.0004, last_close=1000.0, var_95=0.03, cvar_95=0.04, cost_bps=15.0
    )
    assert hold["action"] == "HOLD"
    assert hold["position_size_pct"] == 0.0

    # Strong negative signal -> SELL
    sell = evaluate_decision(
        mean=-0.02, variance=0.0004, last_close=1000.0, var_95=0.05, cvar_95=0.06, cost_bps=15.0
    )
    assert sell["action"] == "SELL"
    assert sell["position_size_pct"] == 0.0

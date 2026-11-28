"""Deterministic quantitative Decision Engine (risk-gated action, Kelly sizing, and brackets)."""

from __future__ import annotations

from typing import Any

import numpy as np


def evaluate_decision(
    mean: float,
    variance: float,
    last_close: float,
    var_95: float,
    cvar_95: float,
    is_stationary: bool = True,
    var_scale: float = 1.0,
    cost_bps: float = 15.0,
    max_weight: float = 0.35,
    max_cvar_95: float = 0.12,
) -> dict[str, Any]:
    """Convert predictive mean, variance, and tail risk into an actionable trade decision."""
    var = max(float(variance), 1e-10)
    std = float(np.sqrt(var))
    z_score = float(mean / std)
    cost_rate = float(cost_bps) / 10000.0
    net_edge = float(mean - cost_rate) if mean > 0 else float(mean + cost_rate)
    rationale: list[str] = []

    # Action classification with transaction-cost and SNR gates
    if mean > cost_rate and z_score >= 0.45 and cvar_95 <= max_cvar_95:
        action = "STRONG BUY"
        rationale.append(f"Expected return +{mean*100:.2f}% clears {cost_bps:.0f} bps cost (z={z_score:.2f})")
    elif mean > cost_rate and z_score >= 0.20 and cvar_95 <= max_cvar_95:
        action = "BUY"
        rationale.append(f"Positive net edge +{net_edge*100:.2f}% above {cost_bps:.0f} bps cost (z={z_score:.2f})")
    elif mean < -cost_rate and z_score <= -0.45:
        action = "SELL"
        rationale.append(f"Downside drift {mean*100:.2f}% exceeds cost band (z={z_score:.2f})")
    elif mean < -cost_rate and z_score <= -0.20:
        action = "REDUCE"
        rationale.append(f"Negative net edge {mean*100:.2f}% (z={z_score:.2f})")
    else:
        action = "HOLD"
        if cvar_95 > max_cvar_95 and mean > cost_rate:
            rationale.append(f"Tail risk CVaR 95% ({cvar_95*100:.2f}%) exceeds {max_cvar_95*100:.1f}% cap")
        else:
            rationale.append(f"Signal (z={z_score:.2f}) within {cost_bps:.0f} bps cost/noise band")

    # Fractional (Half) Kelly position sizing, penalized by AA var_scale and non-stationarity
    if action in ("STRONG BUY", "BUY"):
        raw_kelly = 0.5 * (mean / var)
        penalty = (1.0 / max(float(var_scale), 1.0)) * (1.0 if is_stationary else 0.5)
        pos_weight = float(np.clip(raw_kelly * penalty, 0.02, max_weight))
        if not is_stationary:
            rationale.append("Size halved: return series failed strict stationarity gate")
        if var_scale > 1.25:
            rationale.append(f"Size scaled down by Adaptive Alpha (var_scale={var_scale:.2f}x)")
    else:
        pos_weight = 0.0

    # Risk brackets
    entry = float(last_close)
    stop_loss = float(entry * np.exp(-1.5 * std))
    target_move = max(abs(mean), 2.0 * std)
    target_price = float(entry * np.exp(target_move)) if mean >= 0 else float(entry * np.exp(-target_move))
    risk = max(entry - stop_loss, 1e-6)
    reward = max(abs(target_price - entry), 1e-6)
    risk_reward = float(reward / risk)

    confidence_pct = int(np.clip(abs(z_score) * 100.0, 5.0, 95.0))

    return {
        "action": action,
        "confidence_pct": confidence_pct,
        "z_score": round(z_score, 3),
        "position_size_pct": round(pos_weight * 100.0, 2),
        "entry_price": round(entry, 2),
        "stop_loss": round(stop_loss, 2),
        "target_price": round(target_price, 2),
        "risk_reward": round(risk_reward, 2),
        "cost_bps": float(cost_bps),
        "rationale": rationale,
    }

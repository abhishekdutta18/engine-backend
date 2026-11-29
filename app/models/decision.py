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
    pcr_oi: float | None = None,
    max_pain: float | None = None,
    atm_implied_move_pct: float | None = None,
    llm_signal: float = 0.0,
    llm_veto: bool = False,
) -> dict[str, Any]:
    """Convert predictive mean, variance, tail risk, and F&O sentiment into an actionable trade decision."""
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
    elif mean < -cost_rate and z_score <= -0.45 and cvar_95 <= max_cvar_95:
        action = "SELL"
        rationale.append(f"Downside drift {mean*100:.2f}% exceeds cost band (z={z_score:.2f})")
    elif mean < -cost_rate and z_score <= -0.20 and cvar_95 <= max_cvar_95:
        action = "REDUCE"
        rationale.append(f"Negative net edge {mean*100:.2f}% (z={z_score:.2f})")
    else:
        action = "HOLD"
        if cvar_95 > max_cvar_95 and abs(mean) > cost_rate:
            rationale.append(f"Tail risk CVaR 95% ({cvar_95*100:.2f}%) exceeds {max_cvar_95*100:.1f}% cap")
        else:
            rationale.append(f"Signal (z={z_score:.2f}) within {cost_bps:.0f} bps cost/noise band")

    # Half-Kelly on the cost-adjusted edge. `variance` already includes the Adaptive Alpha var_scale
    # calibration (AutoCorrector.apply), so var_scale is reported but not applied a second time.
    if action in ("STRONG BUY", "BUY"):
        raw_kelly = 0.5 * ((mean - cost_rate) / var)
        penalty = 1.0 if is_stationary else 0.5
        pos_weight = float(np.clip(raw_kelly * penalty, 0.02, max_weight))
        if not is_stationary:
            rationale.append("Size halved: return series failed strict stationarity gate")
        if var_scale > 1.25:
            rationale.append(f"Adaptive Alpha widened variance (var_scale={var_scale:.2f}x), reducing size")
    else:
        pos_weight = 0.0

    # Asynchronous Groq LLM regime-veto & bounded exposure modulation (never arithmetic)
    if llm_veto and action != "HOLD":
        action = "HOLD"
        pos_weight = 0.0
        rationale.append("Groq LLM Regime Veto active: entry overridden to HOLD")
    elif abs(float(llm_signal)) > 0.05 and action in ("STRONG BUY", "BUY"):
        mod = 1.0 + 0.20 * float(np.clip(llm_signal, -1.0, 1.0))
        pos_weight = float(np.clip(pos_weight * mod, 0.02, max_weight))
        rationale.append(f"Groq LLM sentiment ({llm_signal:+.2f}) modulated size ({mod:.2f}x)")

    # Directional risk brackets: SL below entry for long/neutral, above entry for short
    entry = float(last_close)
    is_short = action in ("SELL", "REDUCE") or (action == "HOLD" and mean < 0)
    target_move = max(abs(mean), 2.0 * std)
    if is_short:
        stop_loss = float(entry * np.exp(1.5 * std))
        target_price = float(entry * np.exp(-target_move))
        risk = max(stop_loss - entry, 1e-6)
        reward = max(entry - target_price, 1e-6)
    else:
        stop_loss = float(entry * np.exp(-1.5 * std))
        target_price = float(entry * np.exp(target_move))
        risk = max(entry - stop_loss, 1e-6)
        reward = max(target_price - entry, 1e-6)
    risk_reward = float(reward / risk)

    confidence_adj = 0.0
    fno_context: dict[str, Any] | None = None
    if pcr_oi is not None or max_pain is not None or atm_implied_move_pct is not None:
        fno_context = {
            "pcr_oi": round(float(pcr_oi), 3) if pcr_oi is not None else None,
            "max_pain": round(float(max_pain), 2) if max_pain is not None else None,
            "atm_implied_move_pct": round(float(atm_implied_move_pct) * 100.0, 2)
            if atm_implied_move_pct is not None
            else None,
        }
        if pcr_oi is not None:
            if pcr_oi >= 1.25:
                if action in ("STRONG BUY", "BUY"):
                    confidence_adj += 8.0
                    rationale.append(f"F&O confirmation: Put-heavy PCR ({pcr_oi:.2f}) supports upside")
                elif action in ("SELL", "REDUCE"):
                    confidence_adj -= 5.0
                    rationale.append(f"F&O divergence: High PCR ({pcr_oi:.2f}) indicates put support")
            elif pcr_oi <= 0.70:
                if action in ("STRONG BUY", "BUY"):
                    confidence_adj -= 10.0
                    pos_weight = float(pos_weight * 0.75)
                    rationale.append(f"F&O caution: Call-heavy PCR ({pcr_oi:.2f}) caps upside; size -25%")
                elif action in ("SELL", "REDUCE"):
                    confidence_adj += 8.0
                    rationale.append(f"F&O confirmation: Call-heavy PCR ({pcr_oi:.2f}) reinforces downside")
        if max_pain is not None and entry > 0:
            mp_dist = (entry - float(max_pain)) / entry
            if action in ("STRONG BUY", "BUY") and mp_dist > 0.02:
                rationale.append(f"F&O magnet: Spot is +{mp_dist*100:.1f}% above Max Pain ({max_pain:.0f})")
            elif action in ("STRONG BUY", "BUY") and mp_dist < -0.02:
                rationale.append(f"F&O magnet: Max Pain ({max_pain:.0f}) sits +{-mp_dist*100:.1f}% above spot")
        if atm_implied_move_pct is not None and atm_implied_move_pct > 0 and abs(mean) < 0.25 * atm_implied_move_pct:
            rationale.append(
                f"Expected move ({abs(mean)*100:.2f}%) is muted vs ATM implied move (±{atm_implied_move_pct*100:.2f}%)"
            )

    confidence_pct = int(np.clip(abs(z_score) * 100.0 + confidence_adj, 5.0, 95.0))

    result = {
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
    if fno_context is not None:
        result["fno_context"] = fno_context
    return result


def combine_timeframe_decisions(
    per_tf: dict[str, dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate 15m, 1h, and 1d decisions into a weighted multi-timeframe consensus."""
    if not per_tf:
        raise ValueError("per_tf decisions must not be empty")

    tf_weights = weights or {"15m": 0.20, "1h": 0.35, "1d": 0.45}
    total_w = 0.0
    weighted_z = 0.0
    weighted_size = 0.0
    bull_votes = 0
    bear_votes = 0

    for tf, dec in per_tf.items():
        w = float(tf_weights.get(tf, 0.25))
        total_w += w
        z = float(dec.get("z_score", 0.0))
        weighted_z += w * z
        weighted_size += w * float(dec.get("position_size_pct", 0.0))
        act = str(dec.get("action", "HOLD"))
        if act in ("STRONG BUY", "BUY"):
            bull_votes += 1
        elif act in ("SELL", "REDUCE"):
            bear_votes += 1

    consensus_z = float(weighted_z / max(total_w, 1e-9))
    n_tfs = len(per_tf)
    if consensus_z >= 0.40 and bull_votes >= 2:
        consensus_action = "STRONG BUY"
    elif consensus_z >= 0.18 and bull_votes >= 1 and bear_votes == 0:
        consensus_action = "BUY"
    elif consensus_z <= -0.40 and bear_votes >= 2:
        consensus_action = "SELL"
    elif consensus_z <= -0.18 and bear_votes >= 1 and bull_votes == 0:
        consensus_action = "REDUCE"
    else:
        consensus_action = "HOLD"

    aligned = max(bull_votes, bear_votes) if consensus_action != "HOLD" else (n_tfs - bull_votes - bear_votes)
    alignment_pct = int(round((max(aligned, 0) / n_tfs) * 100.0))
    confidence_pct = int(np.clip(abs(consensus_z) * 100.0 + (alignment_pct * 0.15), 5.0, 95.0))
    consensus_size = round(weighted_size / max(total_w, 1e-9), 2) if consensus_action != "HOLD" else 0.0

    # Pick anchor timeframe matching consensus direction so SL/Target agree with consensus_action
    if consensus_action in ("STRONG BUY", "BUY"):
        matching = [d for d in per_tf.values() if str(d.get("action")) in ("STRONG BUY", "BUY")]
    elif consensus_action in ("SELL", "REDUCE"):
        matching = [d for d in per_tf.values() if str(d.get("action")) in ("SELL", "REDUCE")]
    else:
        matching = []
    anchor = matching[-1] if matching else (per_tf.get("1d") or next(iter(per_tf.values())))
    rationale = [
        f"Multi-TF weighted z-score: {consensus_z:+.3f} across {', '.join(per_tf.keys())}",
        f"Alignment: {bull_votes} bullish / {bear_votes} bearish / {n_tfs - bull_votes - bear_votes} neutral ({alignment_pct}%)",
    ]
    return {
        "consensus_action": consensus_action,
        "consensus_z_score": round(consensus_z, 3),
        "consensus_confidence_pct": confidence_pct,
        "alignment_pct": alignment_pct,
        "position_size_pct": consensus_size,
        "entry_price": anchor.get("entry_price"),
        "stop_loss": anchor.get("stop_loss"),
        "target_price": anchor.get("target_price"),
        "risk_reward": anchor.get("risk_reward"),
        "rationale": rationale,
        "timeframes": per_tf,
    }

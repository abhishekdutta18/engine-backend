"""Regime persistence via the Lo-MacKinlay variance-ratio test (spec Section 1.2).

Replaces the rolling Hurst exponent: R/S Hurst is biased upward on short windows and its
0.45/0.55 thresholds sit inside estimation error. Here a state is declared only at 95%
confidence on the heteroskedasticity-robust z*(q), and must persist K sessions to take effect.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from app.regime.config import HYSTERESIS_K, VR_Q, VR_Z_GATE

TREND = "TREND"
MEAN_REVERT = "MEAN_REVERT"
UNDETERMINED = "UNDETERMINED"


def variance_ratio(returns: Sequence[float] | np.ndarray, q: int = VR_Q) -> tuple[float, float]:
    """Return (VR(q), z*(q)) with overlapping q-period sums and the robust variance of Lo-MacKinlay (1988)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if q < 2 or n < 4 * q:
        raise ValueError(f"need q >= 2 and at least {4 * q} finite returns, got q={q}, n={n}")
    dev = r - r.mean()
    sq = dev * dev
    total_sq = sq.sum()
    if total_sq <= 0.0:
        raise ValueError("returns have zero variance")
    var_1 = total_sq / (n - 1)
    q_sums = np.convolve(dev, np.ones(q), mode="valid")  # overlapping sums of demeaned returns
    m = q * (n - q + 1) * (1.0 - q / n)
    var_q = (q_sums * q_sums).sum() / m
    vr = var_q / var_1

    theta = 0.0
    for j in range(1, q):
        delta_j = n * (sq[j:] * sq[:-j]).sum() / (total_sq * total_sq)
        theta += (2.0 * (q - j) / q) ** 2 * delta_j
    # sqrt(n) * (VR - 1) is asymptotically N(0, theta) under the heteroskedastic random-walk null.
    z_star = math.sqrt(n) * (vr - 1.0) / math.sqrt(theta) if theta > 0 else 0.0
    return float(vr), float(z_star)


def classify_persistence(z_star: float, gate: float = VR_Z_GATE) -> str:
    """TREND / MEAN_REVERT only when |z*| clears the gate; anything else (including NaN) is UNDETERMINED."""
    if not math.isfinite(z_star):
        return UNDETERMINED
    if z_star > gate:
        return TREND
    if z_star < -gate:
        return MEAN_REVERT
    return UNDETERMINED


def apply_hysteresis(raw_states: Sequence[str], k: int = HYSTERESIS_K) -> list[str]:
    """Effective states: a new raw state takes effect only after it is seen k sessions in a row.

    Starts UNDETERMINED, so a short history never asserts a regime it has not confirmed.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    effective: list[str] = []
    current, candidate, run = UNDETERMINED, None, 0
    for state in raw_states:
        if state == current:
            candidate, run = None, 0
        elif state == candidate:
            run += 1
        else:
            candidate, run = state, 1
        if candidate is not None and run >= k:
            current, candidate, run = candidate, None, 0
        effective.append(current)
    return effective

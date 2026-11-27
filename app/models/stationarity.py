"""Stationarity tests (ADF/KPSS) and distribution drift detection (PSI/KS)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.stats import ks_2samp
from statsmodels.tsa.stattools import adfuller, kpss


def check_stationarity(series: np.ndarray | list[float], alpha: float = 0.05) -> dict[str, Any]:
    """Run Augmented Dickey-Fuller and KPSS stationarity tests on a 1D series."""
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 20 or np.std(arr) < 1e-12:
        return {"adf_pvalue": 1.0, "kpss_pvalue": 0.0, "is_stationary": False, "n": len(arr)}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_res = adfuller(arr, autolag="AIC")
        adf_p = float(adf_res[1])
        try:
            _, kpss_p, _, _ = kpss(arr, regression="c", nlags="auto")
            kpss_p = float(kpss_p)
        except Exception:
            kpss_p = 0.1

    is_stat = (adf_p < alpha) and (kpss_p >= alpha)
    return {
        "adf_pvalue": adf_p,
        "kpss_pvalue": kpss_p,
        "is_stationary": bool(is_stat),
        "n": int(len(arr)),
    }


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current distributions."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    n_min = min(len(ref), len(cur))
    if n_min < 10:
        return 0.0

    # Scale bin count with sample size so finite-sample variance stays well below 0.20
    eff_bins = min(bins, max(3, n_min // 25))
    quantiles = np.linspace(0.0, 1.0, eff_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(max(psi, 0.0))


def detect_drift(
    reference: np.ndarray,
    current: np.ndarray,
    psi_threshold: float = 0.20,
    ks_alpha: float = 0.01,
) -> dict[str, Any]:
    """Detect covariate/concept drift using PSI and two-sample KS test."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 15 or len(cur) < 15:
        return {"psi": 0.0, "ks_stat": 0.0, "ks_pvalue": 1.0, "drift_detected": False}

    psi = compute_psi(ref, cur)
    ks_res = ks_2samp(ref, cur)
    ks_stat = float(ks_res.statistic)
    ks_p = float(ks_res.pvalue)
    drift = (psi > psi_threshold) or (ks_p < ks_alpha)
    return {
        "psi": psi,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_p,
        "drift_detected": bool(drift),
    }

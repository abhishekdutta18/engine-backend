"""Ledoit-Wolf shrinkage covariance and constrained mean-variance optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


def optimize_portfolio(
    symbols: list[str],
    expected_returns: np.ndarray,
    returns_df: pd.DataFrame,
    risk_aversion: float = 2.5,
    max_weight: float = 0.35,
    prev_weights: dict[str, float] | None = None,
    turnover_penalty: float = 0.0,
    horizon: int = 1,
    forward_variances: np.ndarray | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Solve constrained mean-variance optimization using Ledoit-Wolf shrinkage covariance.

    When `forward_variances` (epistemic + GARCH conditional variances) is provided,
    reconstructs Sigma_unified = D_total @ R_LW @ D_total using Ledoit-Wolf's
    shrinkage correlation matrix R_LW and forward predictive standard deviations.
    """
    n_assets = len(symbols)
    if n_assets < 2:
        raise ValueError("Portfolio optimization requires at least 2 symbols")
    if len(expected_returns) != n_assets:
        raise ValueError("expected_returns length must match symbols length")

    clean_ret = returns_df[symbols].dropna()
    if len(clean_ret) < 20:
        raise ValueError(f"Insufficient overlapping return observations ({len(clean_ret)} < 20)")

    lw = LedoitWolf().fit(clean_ret.to_numpy(dtype=float))
    cov_lw = lw.covariance_ * max(horizon, 1)
    cov_mode = "ledoit_wolf"

    if forward_variances is not None and len(forward_variances) == n_assets:
        hist_std = np.sqrt(np.maximum(np.diag(cov_lw), 1e-12))
        corr_lw = cov_lw / np.outer(hist_std, hist_std)
        np.fill_diagonal(corr_lw, 1.0)
        fwd_std = np.sqrt(np.maximum(np.asarray(forward_variances, dtype=float), 1e-12))
        cov = corr_lw * np.outer(fwd_std, fwd_std)
        cov_mode = "unified_garch_bayes_lw"
    else:
        cov = cov_lw
    mu = np.asarray(expected_returns, dtype=float)

    # Ensure feasible upper bound so sum(w) <= 1 can still allocate fully if desired
    effective_max = max(max_weight, 1.0 / n_assets)
    bounds = [(0.0, effective_max) for _ in range(n_assets)]
    constraints = [{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)}]
    w_prev = (
        np.array([float(prev_weights.get(sym, 0.0)) for sym in symbols], dtype=float)
        if prev_weights
        else np.zeros(n_assets, dtype=float)
    )
    w0 = w_prev.copy() if prev_weights and np.sum(w_prev) <= 1.0 else np.full(n_assets, min(1.0 / n_assets, effective_max))

    def objective(w: np.ndarray) -> float:
        port_ret = float(mu @ w)
        port_var = float(w @ cov @ w)
        # Smooth L1 turnover penalty for SLSQP differentiability
        to_cost = float(turnover_penalty * np.sum(np.sqrt((w - w_prev) ** 2 + 1e-8))) if turnover_penalty > 0 else 0.0
        return -(port_ret - 0.5 * risk_aversion * port_var - to_cost)

    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success:
        w_opt = np.clip(res.x, 0.0, effective_max)
    else:
        # Never silently fall back to equal weights: keep only positive-expected-return assets
        w_opt = np.clip(np.where(mu > 0.0, w0, 0.0), 0.0, effective_max)
    total_w = float(np.sum(w_opt))
    if total_w > 1.0:
        w_opt = w_opt / total_w

    port_ret = float(mu @ w_opt)
    port_var = float(max(w_opt @ cov @ w_opt, 1e-12))
    port_std = float(np.sqrt(port_var))
    ann_factor = float(np.sqrt(periods_per_year / max(horizon, 1)))
    sharpe = float((port_ret / port_std) * ann_factor) if port_std > 1e-12 else 0.0

    alpha = 0.05
    z = norm.ppf(alpha)
    var_95 = float(-(port_ret + z * port_std))
    cvar_95 = float(-(port_ret - port_std * norm.pdf(z) / alpha))

    return {
        "weights": {sym: float(w) for sym, w in zip(symbols, w_opt)},
        "total_allocation": float(np.sum(w_opt)),
        "turnover": float(np.sum(np.abs(w_opt - w_prev))) if prev_weights else 0.0,
        "expected_return": port_ret,
        "expected_variance": port_var,
        "expected_std": port_std,
        "sharpe_estimate": sharpe,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "shrinkage_alpha": float(lw.shrinkage_),
        "covariance_mode": cov_mode,
        "converged": bool(res.success),
        "solver_message": str(res.message),
    }

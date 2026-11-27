"""Conditional volatility (GARCH(1,1) / EWMA) and tail risk (VaR / CVaR) estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis, norm, skew


@dataclass
class VolatilityEstimate:
    """Conditional variance and tail-risk metrics over a given horizon."""

    variance: float
    std_dev: float
    method: str
    var_95: float
    cvar_95: float


def ewma_variance(returns: np.ndarray, lam: float = 0.94) -> float:
    """Compute RiskMetrics EWMA 1-step-ahead variance on log returns."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 5:
        return 1e-4
    var = float(np.var(r[: min(20, len(r))], ddof=1)) if len(r) > 1 else 1e-4
    var = max(var, 1e-8)
    for val in r:
        var = lam * var + (1.0 - lam) * (val**2)
    return float(max(var, 1e-10))


def estimate_conditional_volatility(
    returns: np.ndarray,
    expected_mean: float = 0.0,
    horizon: int = 1,
) -> VolatilityEstimate:
    """Estimate h-step conditional variance via GARCH(1,1) with EWMA fallback, plus VaR/CVaR."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    method = "ewma"
    var_1d = ewma_variance(r)

    if len(r) >= 60:
        try:
            from arch import arch_model

            # Scale to percentage returns for numerical stability in MLE; prefer Student-t fat tails
            try:
                am = arch_model(r * 100.0, vol="Garch", p=1, q=1, mean="Zero", dist="t")
                res = am.fit(disp="off", show_warning=False)
                method = "garch_1_1_t"
            except Exception:
                am = arch_model(r * 100.0, vol="Garch", p=1, q=1, mean="Zero", dist="normal")
                res = am.fit(disp="off", show_warning=False)
                method = "garch_1_1"
            fcast = res.forecast(horizon=horizon, reindex=False)
            # Cumulative h-step variance in decimal return units
            h_var = float(np.sum(fcast.variance.values[-1, :horizon]) / (100.0**2))
            if np.isfinite(h_var) and h_var > 1e-10:
                var_h = h_var
            else:
                var_h = var_1d * horizon
                method = "ewma"
        except Exception:
            var_h = var_1d * horizon
            method = "ewma"
    else:
        var_h = var_1d * horizon

    var_h = float(max(var_h, 1e-10))
    std_h = float(np.sqrt(var_h))

    # Cornish-Fisher expansion for 95% VaR when sample size >= 20, else Normal
    alpha = 0.05
    z = float(norm.ppf(alpha))
    if len(r) >= 20 and np.std(r) > 1e-12:
        s = float(np.clip(skew(r, bias=False), -2.0, 2.0))
        k = float(np.clip(kurtosis(r, fisher=True, bias=False), -1.0, 6.0))
        z_cf = (
            z
            + (z**2 - 1.0) * s / 6.0
            + (z**3 - 3.0 * z) * k / 24.0
            - (2.0 * z**3 - 5.0 * z) * (s**2) / 36.0
        )
        z_eff = min(z_cf, z)  # conservative: never under-report tail risk vs Normal
    else:
        z_eff = z

    var_95 = float(-(expected_mean + z_eff * std_h))
    tail_scale = abs(z_eff / z)
    cvar_95 = float(max(var_95, -(expected_mean - std_h * (norm.pdf(z) / alpha) * tail_scale)))

    return VolatilityEstimate(
        variance=var_h,
        std_dev=std_h,
        method=method,
        var_95=var_95,
        cvar_95=cvar_95,
    )

"""Precision-weighted Bayesian ensemble combining BayesianRidge, TimesFM, and GARCH."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.models.bayesian_model import BayesianPrediction
from app.models.timesfm_forecaster import TimesFMResult
from app.models.volatility import VolatilityEstimate


@dataclass
class EnsembleOutput:
    """Final combined mean, variance, and component breakdown."""

    mean: float
    variance: float
    components: dict[str, Any]


def combine_forecasts(
    bayes: BayesianPrediction,
    vol: VolatilityEstimate,
    timesfm_res: TimesFMResult | None = None,
) -> EnsembleOutput:
    """Fuse BayesianRidge and optional TimesFM forecasts via inverse-variance weighting."""
    tau_b = 1.0 / max(bayes.variance, 1e-10)
    components: dict[str, Any] = {
        "bayesian_ridge": {"mean": bayes.mean, "variance": bayes.variance},
        "volatility": {"variance": vol.variance, "method": vol.method},
    }

    if timesfm_res is not None:
        tau_t = 1.0 / max(timesfm_res.variance, 1e-10)
        mean = (tau_b * bayes.mean + tau_t * timesfm_res.mean) / (tau_b + tau_t)
        # Account for positive error correlation (~0.5) between price-derived models
        epistemic_var = max(
            1.0 / (tau_b + tau_t),
            0.5 * min(bayes.variance, timesfm_res.variance),
        )
        components["timesfm"] = {
            "mean": timesfm_res.mean,
            "variance": timesfm_res.variance,
            "q10": timesfm_res.q10,
            "q50": timesfm_res.q50,
            "q90": timesfm_res.q90,
        }
    else:
        mean = bayes.mean
        epistemic_var = bayes.variance

    # Total predictive variance = epistemic + aleatoric (GARCH/EWMA)
    total_var = float(epistemic_var + vol.variance)
    return EnsembleOutput(mean=float(mean), variance=total_var, components=components)

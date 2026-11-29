"""Precision-weighted Bayesian ensemble combining BayesianRidge, TimesFM, and GARCH.

Variance decomposition used here:
    total predictive variance = combined epistemic (model) variance + aleatoric variance (GARCH/EWMA)
Observation noise is counted exactly once, through the volatility model. BayesianRidge contributes its
parameter-uncertainty variance; TimesFM's quantile band is predictive, so its epistemic share is the band
variance in excess of the GARCH aleatoric estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.models.bayesian_model import BayesianPrediction
from app.models.timesfm_forecaster import TimesFMResult
from app.models.volatility import VolatilityEstimate

MIN_VARIANCE = 1e-10
# Assumed positive error correlation between two models fit on the same price history
MODEL_ERROR_CORRELATION = 0.5


@dataclass
class EnsembleOutput:
    """Final combined mean, variance, and component breakdown."""

    mean: float
    variance: float
    components: dict[str, Any]


def _bayes_epistemic(bayes: BayesianPrediction) -> float:
    # Models pickled before epistemic_variance existed fall back to their predictive variance
    epi = bayes.epistemic_variance if bayes.epistemic_variance is not None else bayes.variance
    return max(float(epi), MIN_VARIANCE)


def combine_forecasts(
    bayes: BayesianPrediction,
    vol: VolatilityEstimate,
    timesfm_res: TimesFMResult | None = None,
) -> EnsembleOutput:
    """Fuse BayesianRidge and optional TimesFM forecasts via inverse-variance weighting."""
    epi_b = _bayes_epistemic(bayes)
    components: dict[str, Any] = {
        "bayesian_ridge": {"mean": bayes.mean, "variance": bayes.variance, "epistemic_variance": epi_b},
        "volatility": {"variance": vol.variance, "method": vol.method},
    }

    if timesfm_res is None:
        mean = float(bayes.mean)
        epistemic_var = epi_b
    else:
        # Weight means by full predictive precision (each model's expected squared error)
        tau_b = 1.0 / max(bayes.variance, MIN_VARIANCE)
        tau_t = 1.0 / max(timesfm_res.variance, MIN_VARIANCE)
        w_b = tau_b / (tau_b + tau_t)
        w_t = 1.0 - w_b
        mean = float(w_b * bayes.mean + w_t * timesfm_res.mean)

        epi_t = max(float(timesfm_res.variance) - float(vol.variance), MIN_VARIANCE)
        cross = 2.0 * MODEL_ERROR_CORRELATION * w_b * w_t * float(np.sqrt(epi_b * epi_t))
        epistemic_var = float(w_b**2 * epi_b + w_t**2 * epi_t + cross)
        components["timesfm"] = {
            "mean": timesfm_res.mean,
            "variance": timesfm_res.variance,
            "epistemic_variance": epi_t,
            "weight": round(w_t, 4),
            "q10": timesfm_res.q10,
            "q50": timesfm_res.q50,
            "q90": timesfm_res.q90,
        }

    total_var = float(epistemic_var + vol.variance)
    components["epistemic_variance"] = float(epistemic_var)
    return EnsembleOutput(mean=float(mean), variance=total_var, components=components)

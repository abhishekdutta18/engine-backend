"""Optional Google TimesFM 2.5 (200M) zero-shot quantile forecaster."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TimesFMResult:
    """Probabilistic return forecast extracted from TimesFM quantile head."""

    mean: float
    variance: float
    q10: float
    q50: float
    q90: float


class TimesFMForecaster:
    """Lazy-loading wrapper around TimesFM 2.5 200M PyTorch CPU model."""

    def __init__(
        self,
        enabled: bool = False,
        model_id: str = "google/timesfm-2.5-200m-pytorch",
        max_context: int = 512,
        max_horizon: int = 64,
        cpu_threads: int = 4,
    ) -> None:
        self.enabled = enabled
        self.model_id = model_id
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.cpu_threads = cpu_threads
        self._model = None

    def _ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        if self._model is not None:
            return True
        try:
            import torch
            import timesfm

            torch.set_num_threads(self.cpu_threads)
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.model_id)
            model.compile(
                timesfm.ForecastConfig(
                    max_context=self.max_context,
                    max_horizon=self.max_horizon,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    fix_quantile_crossing=True,
                    infer_is_positive=False,  # log-returns are signed
                )
            )
            self._model = model
            return True
        except Exception as exc:
            logger.warning("TimesFM unavailable (%s); continuing without TimesFM", exc)
            return False

    def forecast_returns(self, log_returns: np.ndarray, horizon: int = 1) -> TimesFMResult | None:
        """Forecast cumulative h-step log return and variance from causal log-return history."""
        if not self._ensure_loaded():
            return None

        r = np.asarray(log_returns, dtype=float)
        r = r[np.isfinite(r)]
        if len(r) < 30:
            return None

        ctx = r[-self.max_context :]
        point_fc, quant_fc = self._model.forecast(horizon=horizon, inputs=[ctx])
        # Sum 1-step log returns across horizon to get h-step cumulative log return
        # quant_fc shape: (1, horizon, 10) -> idx 0=mean, 1=q10, 5=q50, 9=q90
        mean_h = float(np.sum(quant_fc[0, :horizon, 0]))
        q10_h = float(np.sum(quant_fc[0, :horizon, 1]))
        q50_h = float(np.sum(point_fc[0, :horizon]))
        q90_h = float(np.sum(quant_fc[0, :horizon, 9]))

        # Convert 80% interquantile range (q90 - q10) to Gaussian-equivalent std/variance
        spread = max(q90_h - q10_h, 1e-6)
        std_equiv = spread / (2.0 * 1.2815515655)
        var_h = float(max(std_equiv**2, 1e-10))
        return TimesFMResult(mean=mean_h, variance=var_h, q10=q10_h, q50=q50_h, q90=q90_h)

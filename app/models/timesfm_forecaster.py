"""Optional Google TimesFM 2.5 (200M) zero-shot quantile forecaster."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# z-score of the 90th percentile: (q90 - q10) spans 2 * 1.2815515655 standard deviations
Z_Q90 = 1.2815515655
MIN_VARIANCE = 1e-10
MIN_SPREAD = 1e-6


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
        adapter_dir: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.model_id = model_id
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.cpu_threads = cpu_threads
        self.adapter_dir = adapter_dir
        self._model = None
        self._is_hf_peft = False
        self._load_lock = threading.RLock()

    def _ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            return self._load_model()

    def _load_model(self) -> bool:
        """Load the LoRA-adapted or base TimesFM model; caller must hold `_load_lock`."""
        # Prefer fine-tuned HuggingFace + PEFT LoRA adapter if present on disk
        if self.adapter_dir is not None and (self.adapter_dir / "adapter_config.json").exists():
            try:
                import torch
                from peft import PeftModel
                from transformers import TimesFm2_5ModelForPrediction

                torch.set_num_threads(self.cpu_threads)
                base_id = "google/timesfm-2.5-200m-transformers"
                base = TimesFm2_5ModelForPrediction.from_pretrained(base_id, torch_dtype=torch.float32)
                peft_model = PeftModel.from_pretrained(base, str(self.adapter_dir))
                peft_model.eval()
                self._model = peft_model
                self._is_hf_peft = True
                return True
            except Exception as exc:
                logger.warning("Failed loading TimesFM LoRA adapter (%s); falling back to base", exc)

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
            self._is_hf_peft = False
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
        if self._is_hf_peft:
            import torch

            with torch.no_grad():
                t_ctx = torch.tensor(ctx, dtype=torch.float32)
                out = self._model(past_values=[t_ctx], truncate_negative=False)
                mean_arr = out.mean_predictions.detach().cpu().numpy()
                full_arr = out.full_predictions.detach().cpu().numpy()
            # full_predictions shape: (1, max_horizon, 10) -> idx 1=q10, 5=q50, 9=q90
            step_mean = mean_arr[0, :horizon]
            step_q10 = full_arr[0, :horizon, 1]
            step_q50 = full_arr[0, :horizon, 5]
            step_q90 = full_arr[0, :horizon, 9]
        else:
            point_fc, quant_fc = self._model.forecast(horizon=horizon, inputs=[ctx])
            # quant_fc shape: (1, horizon, 10) -> idx 0=mean, 1=q10, 5=q50, 9=q90
            step_mean = quant_fc[0, :horizon, 0]
            step_q10 = quant_fc[0, :horizon, 1]
            step_q50 = point_fc[0, :horizon]
            step_q90 = quant_fc[0, :horizon, 9]
        return aggregate_step_quantiles(step_mean, step_q10, step_q50, step_q90)


def aggregate_step_quantiles(
    step_mean: np.ndarray, step_q10: np.ndarray, step_q50: np.ndarray, step_q90: np.ndarray
) -> TimesFMResult:
    """Aggregate per-step 1-bar log-return forecasts into an h-step cumulative forecast.

    Means add across steps. Quantiles do NOT add (that assumes perfectly correlated steps): each step's
    80% band is converted to a Gaussian-equivalent variance and variances are summed,
    sigma_h^2 = sum_k sigma_k^2, treating step-ahead errors as uncorrelated. The reported h-step q10/q90
    are the Gaussian quantiles implied by that summed variance.
    """
    spreads = np.maximum(np.asarray(step_q90, dtype=float) - np.asarray(step_q10, dtype=float), MIN_SPREAD)
    step_var = (spreads / (2.0 * Z_Q90)) ** 2
    var_h = float(max(np.sum(step_var), MIN_VARIANCE))
    mean_h = float(np.sum(step_mean))
    std_h = float(np.sqrt(var_h))
    return TimesFMResult(
        mean=mean_h,
        variance=var_h,
        q10=mean_h - Z_Q90 * std_h,
        q50=float(np.sum(step_q50)),
        q90=mean_h + Z_Q90 * std_h,
    )

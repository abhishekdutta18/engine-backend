"""Online Adaptive Alpha (residual bias + variance calibration) auto-correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class AdaptiveState:
    """Online EMA state for residual bias correction and variance scaling."""

    bias: float = 0.0
    var_scale: float = 1.0
    n_reconciled: int = 0
    last_error: float = 0.0
    needs_retrain: bool = False


class AutoCorrector:
    """Reconciles past predictions against realized returns and calibrates future outputs."""

    def __init__(self, ema_alpha: float = 0.20, shock_z: float = 2.0) -> None:
        self.ema_alpha = ema_alpha
        self.shock_z = shock_z

    def reconcile_and_update(
        self,
        state: AdaptiveState,
        pending_preds: list[dict[str, Any]],
        df_bars: pd.DataFrame,
        horizon: int,
    ) -> tuple[AdaptiveState, list[int]]:
        """Match logged predictions against newly realized closes and update EMA state."""
        if df_bars.empty or not pending_preds:
            return state, []

        ts_list = df_bars["ts"].astype(str).tolist()
        closes = df_bars["close"].astype(float).to_numpy()
        ts_to_idx = {t: i for i, t in enumerate(ts_list)}

        bias = state.bias
        var_scale = state.var_scale
        n_rec = state.n_reconciled
        last_err = state.last_error
        shock_detected = False
        reconciled_ids: list[int] = []

        for pred in pending_preds:
            as_of = str(pred["as_of_ts"])
            idx = ts_to_idx.get(as_of)
            if idx is None or idx + horizon >= len(closes):
                continue

            realized_ret = float(np.log(closes[idx + horizon] / closes[idx]))
            raw_mean = float(pred["raw_mean"])
            raw_var = max(float(pred["raw_var"]), 1e-10)
            err = realized_ret - raw_mean

            # EMA bias update + normalized squared error variance calibration
            bias = (1.0 - self.ema_alpha) * bias + self.ema_alpha * err
            norm_sq = float(np.clip((err**2) / raw_var, 0.25, 4.0))
            var_scale = (1.0 - self.ema_alpha) * var_scale + self.ema_alpha * norm_sq

            if abs(err) > self.shock_z * np.sqrt(raw_var):
                shock_detected = True

            last_err = err
            n_rec += 1
            reconciled_ids.append(int(pred["id"]))

        return (
            AdaptiveState(
                bias=float(bias),
                var_scale=float(np.clip(var_scale, 0.25, 4.0)),
                n_reconciled=n_rec,
                last_error=float(last_err),
                needs_retrain=shock_detected,
            ),
            reconciled_ids,
        )

    @staticmethod
    def apply(raw_mean: float, raw_var: float, state: AdaptiveState) -> tuple[float, float]:
        """Apply bounded bias correction and variance calibration."""
        raw_std = float(np.sqrt(max(raw_var, 1e-10)))
        bounded_bias = float(np.clip(state.bias, -raw_std, raw_std))
        adj_mean = float(raw_mean + bounded_bias)
        adj_var = float(max(raw_var * state.var_scale, 1e-10))
        return adj_mean, adj_var

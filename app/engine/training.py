"""Drift-gated training, out-of-sample champion/challenger promotion, adaptive alpha and rollback."""

from __future__ import annotations

import logging
import logging
from typing import Any

import numpy as np
import pandas as pd

from app.data.features import build_stationary_features
from app.engine.base import EngineState
from app.models.auto_corrector import AdaptiveState
from app.models.bayesian_model import BayesianReturnModel
from app.models.stationarity import detect_drift

logger = logging.getLogger(__name__)


class TrainingMixin(EngineState):
    """Drift-gated training, out-of-sample champion/challenger promotion, adaptive alpha and rollback."""

    def reconcile_adaptive_alpha(self, symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, Any]:
        """Reconcile pending predictions with newly arrived bars and update Adaptive Alpha state."""
        store_sym = self._storage_symbol(symbol, timeframe)
        df = self.storage.load_bars(store_sym)
        pending = self.storage.load_pending_predictions(store_sym, horizon)
        raw_state = self.storage.load_adaptive_state(store_sym, horizon)
        state = AdaptiveState(
            bias=raw_state["bias"],
            var_scale=raw_state["var_scale"],
            n_reconciled=raw_state["n_reconciled"],
            last_error=raw_state["last_error"],
        )
        new_state, reconciled_ids = self.auto_corrector.reconcile_and_update(state, pending, df, horizon)
        if reconciled_ids:
            self.storage.mark_predictions_reconciled(reconciled_ids)
            self.storage.save_adaptive_state(
                store_sym,
                horizon,
                new_state.bias,
                new_state.var_scale,
                new_state.n_reconciled,
                new_state.last_error,
            )
            if new_state.needs_retrain:
                try:
                    self.train_symbol(symbol, horizon=horizon, force=True, timeframe=timeframe)
                except ValueError as exc:
                    logger.warning("Shock-triggered retrain failed for %s (%s): %s", symbol, timeframe, exc)
        return {
            "symbol": symbol,
            "horizon": horizon,
            "timeframe": timeframe,
            "bias": new_state.bias,
            "var_scale": new_state.var_scale,
            "n_reconciled": new_state.n_reconciled,
            "last_error": new_state.last_error,
            "reconciled_now": len(reconciled_ids),
        }

    def train_symbol(self, symbol: str, horizon: int = 1, force: bool = False, timeframe: str = "1d") -> dict[str, Any]:
        """Train (or drift-check and retrain) BayesianReturnModel for a symbol."""
        store_sym = self._storage_symbol(symbol, timeframe)
        df = self._ensure_bars(symbol, timeframe=timeframe)
        feat_df = build_stationary_features(df, horizon=horizon)
        train_df = feat_df.dropna(subset=["target_return"]).copy()
        if len(train_df) < 30:
            raise ValueError(f"Insufficient training observations for {symbol} ({len(train_df)} < 30)")

        returns = train_df["ret_1d"].to_numpy(dtype=float)
        mid = len(returns) // 2
        drift_info = detect_drift(
            returns[:mid],
            returns[mid:],
            psi_threshold=self.settings.drift_psi_threshold,
            ks_alpha=self.settings.drift_ks_alpha,
        )

        existing = self.storage.load_latest_model(store_sym, horizon)
        if existing is not None and not force and not drift_info["drift_detected"]:
            pending = self.storage.pending_buffer_count(store_sym)
            if pending < self.settings.buffer_train_threshold:
                _, metrics = existing
                self.storage.log_drift(store_sym, drift_info["psi"], drift_info["ks_pvalue"], False)
                return {"status": "skipped_no_drift", "drift": drift_info, "metrics": metrics}

        # Chronological 80/20 split with `horizon` purged boundary rows to prevent multi-step leakage
        split_idx = max(30 + horizon, int(len(train_df) * 0.8))
        fit_end = max(30, split_idx - horizon)
        fit_slice = train_df.iloc[:fit_end]
        val_slice = train_df.iloc[split_idx:]

        challenger = BayesianReturnModel()
        metrics = challenger.fit(fit_slice)
        metrics["drift"] = drift_info

        activate = True
        status = "trained"
        if len(val_slice) >= 5:
            val_preds = np.array([challenger.predict_row(r).mean for _, r in val_slice.iterrows()])
            val_acts = val_slice["target_return"].to_numpy(dtype=float)
            metrics["val_rmse"] = float(np.sqrt(np.mean((val_preds - val_acts) ** 2)))

        if existing is not None and not force and not drift_info["drift_detected"]:
            activate, status = self._champion_challenger_gate(
                challenger, existing, train_df, val_slice, horizon, metrics
            )

        if activate:
            # Refit on full train_df after passing challenger gate
            challenger.fit(train_df)
            metrics["train_end_ts"] = str(train_df["ts"].iloc[-1])
        else:
            metrics["train_end_ts"] = str(fit_slice["ts"].iloc[-1])

        self.storage.save_model(store_sym, horizon, challenger, metrics, activate=activate)
        self.storage.mark_buffer_processed(store_sym)
        self.storage.log_drift(store_sym, drift_info["psi"], drift_info["ks_pvalue"], activate)
        return {"status": status, "timeframe": timeframe, "drift": drift_info, "metrics": metrics}

    @staticmethod
    def _champion_challenger_gate(
        challenger: BayesianReturnModel,
        existing: tuple[Any, dict[str, Any]],
        train_df: pd.DataFrame,
        val_slice: pd.DataFrame,
        horizon: int,
        metrics: dict[str, Any],
    ) -> tuple[bool, str]:
        """Compare challenger vs champion strictly on rows neither model was trained on.

        Eligible rows are in the challenger's purged holdout AND at least `horizon` bars after the
        champion's `train_end_ts`, so neither the champion's features nor its overlapping forward
        targets leak into the comparison. Legacy champions without a stored cutoff cannot be judged
        out-of-sample, so the challenger is promoted.
        """
        champ_model, champ_metrics = existing
        cutoff = champ_metrics.get("train_end_ts")
        if not cutoff:
            return True, "trained_legacy_champion_replaced"

        ts = train_df["ts"].astype(str).reset_index(drop=True)
        after_cutoff = ts[ts > str(cutoff)]
        if len(after_cutoff) <= horizon:
            return False, "rejected_insufficient_oos"
        first_clean_ts = after_cutoff.iloc[horizon]
        oos = val_slice[val_slice["ts"].astype(str) >= first_clean_ts]
        metrics["champion_oos_rows"] = int(len(oos))
        if len(oos) < 5:
            return False, "rejected_insufficient_oos"

        acts = oos["target_return"].to_numpy(dtype=float)
        chal_preds = np.array([challenger.predict_row(r).mean for _, r in oos.iterrows()])
        champ_preds = np.array([champ_model.predict_row(r).mean for _, r in oos.iterrows()])
        chal_rmse = float(np.sqrt(np.mean((chal_preds - acts) ** 2)))
        champ_rmse = float(np.sqrt(np.mean((champ_preds - acts) ** 2)))
        metrics["challenger_oos_rmse"] = chal_rmse
        metrics["champion_oos_rmse"] = champ_rmse
        if chal_rmse > champ_rmse * 1.02:
            return False, "rejected_challenger"
        return True, "trained"

    def rollback(self, symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, Any]:
        """Roll back to the previous model artifact for (symbol, horizon, timeframe)."""
        return self.storage.rollback_model(self._storage_symbol(symbol, timeframe), horizon)

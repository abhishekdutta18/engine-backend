"""Bayesian Ridge regression model with epistemic variance and exact feature attributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import RobustScaler

from app.data.features import FEATURE_COLUMNS, mad_winsorize


MIN_VARIANCE = 1e-10


@dataclass
class BayesianPrediction:
    """Mean, variances, and additive feature attributions.

    `variance` is the full predictive variance (parameter uncertainty + observation noise 1/alpha_).
    `epistemic_variance` is the parameter-uncertainty part only; combine it with an external aleatoric
    estimate (GARCH/EWMA) instead of `variance` to avoid counting observation noise twice.
    """

    mean: float
    variance: float
    attributions: dict[str, float]
    epistemic_variance: float | None = None


class BayesianReturnModel:
    """Causal BayesianRidge predictor fit strictly on training data with optional PCA orthogonalization."""

    def __init__(
        self,
        feature_names: list[str] | None = None,
        use_pca: bool = True,
        pca_variance: float = 0.95,
    ) -> None:
        self.feature_names = feature_names or list(FEATURE_COLUMNS)
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.scaler = RobustScaler()
        self.pca: PCA | None = None
        self.model = BayesianRidge(fit_intercept=True, compute_score=True)
        self.feature_bounds_: dict[str, tuple[float, float]] = {}
        self.is_fitted = False

    def fit(self, df_train: pd.DataFrame) -> dict[str, Any]:
        """Fit scaler, optional PCA, and BayesianRidge strictly on training rows (zero lookahead)."""
        train = df_train.dropna(subset=self.feature_names + ["target_return"]).copy()
        if len(train) < 30:
            raise ValueError(f"Insufficient training rows ({len(train)} < 30)")

        X_raw = train[self.feature_names].copy()
        self.feature_bounds_ = {}
        for col in self.feature_names:
            clipped = mad_winsorize(X_raw[col])
            self.feature_bounds_[col] = (float(clipped.min()), float(clipped.max()))
            X_raw[col] = clipped

        y = mad_winsorize(train["target_return"]).to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X_raw.to_numpy(dtype=float))
        if self.use_pca:
            n_comp = min(len(self.feature_names), len(train) - 1)
            if isinstance(self.pca_variance, float) and 0.0 < self.pca_variance < 1.0 and n_comp >= len(self.feature_names):
                self.pca = PCA(n_components=self.pca_variance, svd_solver="full")
            else:
                self.pca = PCA(n_components=max(1, min(10, n_comp)))
            X_model = self.pca.fit_transform(X_scaled)
        else:
            self.pca = None
            X_model = X_scaled

        self.model.fit(X_model, y)
        self.is_fitted = True

        y_hat, y_std = self.model.predict(X_model, return_std=True)
        resid = y - y_hat
        return {
            "n_train": int(len(train)),
            "n_components": int(X_model.shape[1]),
            "alpha_": float(self.model.alpha_),
            "lambda_": float(self.model.lambda_),
            "train_rmse": float(np.sqrt(np.mean(resid**2))),
            "mean_pred_std": float(np.mean(y_std)),
        }

    def predict_row(self, row: pd.Series | dict[str, float]) -> BayesianPrediction:
        """Predict mean, epistemic variance, and exact linear attributions for one observation."""
        if not self.is_fitted:
            raise RuntimeError("BayesianReturnModel must be fitted before prediction")

        bounds = getattr(self, "feature_bounds_", {})
        vals = []
        for col in self.feature_names:
            v = float(row[col])
            if col in bounds:
                lo, hi = bounds[col]
                v = float(np.clip(v, lo, hi))
            vals.append(v)
        x_vec = np.array([vals], dtype=float)
        x_scaled = self.scaler.transform(x_vec)
        pca = getattr(self, "pca", None)
        x_model = pca.transform(x_scaled) if pca is not None else x_scaled
        mean_arr, std_arr = self.model.predict(x_model, return_std=True)
        mean = float(mean_arr[0])
        predictive_var = float(std_arr[0] ** 2)
        variance = max(predictive_var, MIN_VARIANCE)
        epistemic = max(predictive_var - 1.0 / float(self.model.alpha_), MIN_VARIANCE)

        # Project weights back to centered scaled feature space so intercept + sum(attributions) == mean
        if pca is not None:
            effective_coef = self.model.coef_ @ pca.components_
            contribs = effective_coef * (x_scaled[0] - pca.mean_)
        else:
            contribs = self.model.coef_ * x_scaled[0]
        attributions = {name: float(val) for name, val in zip(self.feature_names, contribs)}
        return BayesianPrediction(
            mean=mean, variance=variance, attributions=attributions, epistemic_variance=epistemic
        )

"""Bayesian Ridge regression model with epistemic variance and exact feature attributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import RobustScaler

from app.data.features import FEATURE_COLUMNS, mad_winsorize


@dataclass
class BayesianPrediction:
    """Mean, epistemic variance, and additive feature attributions."""

    mean: float
    variance: float
    attributions: dict[str, float]


class BayesianReturnModel:
    """Causal BayesianRidge predictor fit strictly on training data."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names or list(FEATURE_COLUMNS)
        self.scaler = RobustScaler()
        self.model = BayesianRidge(fit_intercept=True, compute_score=True)
        self.feature_bounds_: dict[str, tuple[float, float]] = {}
        self.is_fitted = False

    def fit(self, df_train: pd.DataFrame) -> dict[str, Any]:
        """Fit scaler and BayesianRidge strictly on training rows (zero lookahead)."""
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
        self.model.fit(X_scaled, y)
        self.is_fitted = True

        y_hat, y_std = self.model.predict(X_scaled, return_std=True)
        resid = y - y_hat
        return {
            "n_train": int(len(train)),
            "alpha_": float(self.model.alpha_),
            "lambda_": float(self.model.lambda_),
            "train_rmse": float(np.sqrt(np.mean(resid**2))),
            "mean_pred_std": float(np.mean(y_std)),
        }

    def predict_row(self, row: pd.Series | dict[str, float]) -> BayesianPrediction:
        """Predict mean, epistemic variance, and exact linear attributions for one observation."""
        if not self.is_fitted:
            raise RuntimeError("BayesianReturnModel must be fitted before prediction")

        vals = []
        for col in self.feature_names:
            v = float(row[col])
            if col in self.feature_bounds_:
                lo, hi = self.feature_bounds_[col]
                v = float(np.clip(v, lo, hi))
            vals.append(v)
        x_vec = np.array([vals], dtype=float)
        x_scaled = self.scaler.transform(x_vec)
        mean_arr, std_arr = self.model.predict(x_scaled, return_std=True)
        mean = float(mean_arr[0])
        variance = float(max(std_arr[0] ** 2, 1e-10))

        # Exact additive contribution in scaled feature space: w_j * x_scaled_j
        contribs = self.model.coef_ * x_scaled[0]
        attributions = {name: float(val) for name, val in zip(self.feature_names, contribs)}
        return BayesianPrediction(mean=mean, variance=variance, attributions=attributions)

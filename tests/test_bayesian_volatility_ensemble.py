"""Tests for BayesianRidge, GARCH/EWMA volatility, TimesFM wrapper, and ensemble."""

from __future__ import annotations

import numpy as np

from app.data.features import build_stationary_features
from app.models.auto_corrector import AdaptiveState, AutoCorrector
from app.models.bayesian_model import BayesianReturnModel
from app.models.ensemble import combine_forecasts
from app.models.timesfm_forecaster import TimesFMForecaster, TimesFMResult
from app.models.volatility import estimate_conditional_volatility
from tests.conftest import make_synthetic_ohlcv


def test_bayesian_model_mean_variance_and_attributions() -> None:
    df = make_synthetic_ohlcv(n=200, seed=11)
    feat = build_stationary_features(df, horizon=1)
    train = feat.dropna(subset=["target_return"]).iloc[:-1]

    model = BayesianReturnModel()
    metrics = model.fit(train)
    assert metrics["n_train"] == len(train)

    pred = model.predict_row(feat.iloc[-1])
    assert pred.variance > 0
    reconstructed = model.model.intercept_ + sum(pred.attributions.values())
    assert np.isclose(reconstructed, pred.mean, atol=1e-9)


def test_volatility_and_precision_weighted_ensemble() -> None:
    df = make_synthetic_ohlcv(n=180, seed=21)
    feat = build_stationary_features(df, horizon=1)
    returns = feat["ret_1d"].to_numpy(dtype=float)

    vol = estimate_conditional_volatility(returns, expected_mean=0.001, horizon=1)
    assert vol.variance > 0
    assert vol.cvar_95 >= vol.var_95 > 0

    model = BayesianReturnModel()
    model.fit(feat.dropna(subset=["target_return"]))
    b_pred = model.predict_row(feat.iloc[-1])

    tfm = TimesFMResult(mean=0.004, variance=0.0001, q10=-0.01, q50=0.004, q90=0.018)
    ens = combine_forecasts(b_pred, vol, tfm)
    assert "timesfm" in ens.components
    assert min(b_pred.mean, tfm.mean) <= ens.mean <= max(b_pred.mean, tfm.mean)
    assert ens.variance >= vol.variance


def test_timesfm_forecaster_quantiles_with_mock_backend() -> None:
    forecaster = TimesFMForecaster(enabled=True)
    mock_model = type("MockTimesFM", (), {})()

    # Quantile shape: (batch=1, horizon=2, 10) -> idx 0=mean, 1=q10, 9=q90
    q_arr = np.zeros((1, 2, 10), dtype=float)
    q_arr[0, :, 0] = 0.002
    q_arr[0, :, 1] = -0.010
    q_arr[0, :, 9] = 0.014
    p_arr = np.full((1, 2), 0.002, dtype=float)
    mock_model.forecast = lambda horizon, inputs: (p_arr, q_arr)
    forecaster._model = mock_model

    res = forecaster.forecast_returns(np.random.default_rng(1).normal(0, 0.01, 100), horizon=2)
    assert res is not None
    assert np.isclose(res.mean, 0.004)
    # Per-step variance from the q10..q90 band, summed over the horizon (sqrt(h) widening),
    # not the per-step quantiles summed linearly.
    z = 1.2815515655446004
    step_var = (0.024 / (2.0 * z)) ** 2
    assert np.isclose(res.variance, 2.0 * step_var)
    assert np.isclose(res.q10, 0.004 - z * np.sqrt(2.0 * step_var))
    assert np.isclose(res.q90, 0.004 + z * np.sqrt(2.0 * step_var))
    assert res.q90 - res.q10 < 2 * (0.014 - (-0.010))


def test_adaptive_alpha_auto_corrector_reconciles_and_calibrates() -> None:
    df = make_synthetic_ohlcv(n=60, seed=7)
    ac = AutoCorrector(ema_alpha=0.5, shock_z=2.0)
    pending = [{"id": 1, "as_of_ts": df.iloc[10]["ts"], "raw_mean": 0.0, "raw_var": 0.0001}]
    new_state, rec_ids = ac.reconcile_and_update(AdaptiveState(), pending, df, horizon=1)
    assert rec_ids == [1]
    assert new_state.n_reconciled == 1
    adj_m, adj_v = ac.apply(0.001, 0.0001, new_state)
    assert np.isfinite(adj_m) and adj_v > 0

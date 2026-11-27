"""Tests for causal feature engineering, Upstox V3 parsing, stationarity, and drift."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from app.data.features import (
    FEATURE_COLUMNS,
    build_stationary_features,
    compute_beta_residual_returns,
    detect_corporate_action_jumps,
    wilder_rsi,
)
from app.data.market_feed import sanitize_ohlcv
from app.data.upstox_feed import UpstoxFeedClient, UpstoxTickAggregator, parse_upstox_tick_payload
from app.models.stationarity import check_stationarity, detect_drift
from tests.conftest import make_synthetic_ohlcv


def test_build_stationary_features_is_strictly_causal(sample_ohlcv: pd.DataFrame) -> None:
    feat_orig = build_stationary_features(sample_ohlcv, horizon=2)
    assert len(FEATURE_COLUMNS) == 27
    assert feat_orig["target_return"].iloc[-2:].isna().all()
    assert feat_orig[FEATURE_COLUMNS].notna().all().all()

    # Mutating future bar prices must not alter earlier feature rows
    mutated = sample_ohlcv.copy()
    mutated.loc[mutated.index[-1], "close"] *= 2.5
    feat_mut = build_stationary_features(mutated, horizon=2)
    pd.testing.assert_frame_equal(
        feat_orig.iloc[:-2][FEATURE_COLUMNS].reset_index(drop=True),
        feat_mut.iloc[:-2][FEATURE_COLUMNS].reset_index(drop=True),
    )


def test_wilder_rsi_and_sanitize_edge_cases() -> None:
    flat = pd.Series([100.0] * 30)
    assert np.allclose(wilder_rsi(flat, 14).iloc[-1], 50.0)

    up = pd.Series(np.linspace(100.0, 150.0, 30))
    assert wilder_rsi(up, 14).iloc[-1] == 100.0

    dirty = pd.DataFrame(
        {
            "ts": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "open": [10.0, -5.0, 12.0],
            "high": [9.0, 10.0, 11.0],
            "low": [11.0, 8.0, 13.0],
            "close": [10.5, 0.0, 12.5],
            "volume": [100.0, 200.0, -50.0],
        }
    )
    clean = sanitize_ohlcv(dirty)
    assert len(clean) == 2  # row with close=0 dropped, not backfilled
    assert (clean["high"] >= clean["close"]).all()
    assert (clean["low"] <= clean["open"]).all()
    assert (clean["volume"] >= 0.0).all()


def test_stationarity_and_drift_detection() -> None:
    rng = np.random.default_rng(7)
    stationary = rng.normal(0.0, 0.01, size=200)
    random_walk = np.cumsum(stationary) + 100.0

    assert check_stationarity(stationary)["is_stationary"] is True
    assert check_stationarity(random_walk)["is_stationary"] is False

    same = detect_drift(stationary[:100], stationary[100:])
    assert same["drift_detected"] is False

    shifted = detect_drift(stationary[:100], rng.normal(0.15, 0.05, size=100))
    assert shifted["drift_detected"] is True


def test_upstox_historical_candle_parsing() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-05-02T00:00:00+05:30", 102.0, 105.0, 101.0, 104.0, 50000, 0],
                ["2026-05-01T00:00:00+05:30", 100.0, 103.0, 99.0, 102.0, 45000, 0],
            ]
        },
    }
    mock_resp.raise_for_status.return_value = None

    with patch("app.data.upstox_feed.requests.get", return_value=mock_resp) as mock_get:
        client = UpstoxFeedClient(access_token="dummy-token")
        df = client.fetch_historical_candles("NSE_EQ|INE848E01016", to_date="2026-05-02", from_date="2026-05-01")
        assert mock_get.called
        assert list(df["ts"]) == ["2026-05-01", "2026-05-02"]
        assert float(df.iloc[-1]["close"]) == 104.0


def test_upstox_ws_tick_aggregator_and_corporate_action_beta() -> None:
    agg = UpstoxTickAggregator()
    msg1 = '{"feeds": {"NSE_EQ|INE1": {"fullFeed": {"marketFF": {"ltpc": {"ltp": 100.0}, "vtt": 1000}}}}}'
    msg2 = '{"feeds": {"NSE_EQ|INE1": {"fullFeed": {"marketFF": {"ltpc": {"ltp": 105.0}, "vtt": 1500}}}}}'
    agg.ingest_feeds(parse_upstox_tick_payload(msg1), ts_date="2026-11-27")
    bars = agg.ingest_feeds(parse_upstox_tick_payload(msg2), ts_date="2026-11-27")
    df_ws = bars["NSE_EQ|INE1"]
    assert float(df_ws.iloc[0]["open"]) == 100.0
    assert float(df_ws.iloc[0]["high"]) == 105.0
    assert float(df_ws.iloc[0]["close"]) == 105.0

    df_jump = make_synthetic_ohlcv(n=40, seed=3)
    df_jump.loc[df_jump.index[-1], "close"] *= 2.0
    assert len(detect_corporate_action_jumps(df_jump)) >= 1

    rng = np.random.default_rng(12)
    bench = pd.Series(rng.normal(0.0, 0.01, 100))
    asset = 1.5 * bench + pd.Series(rng.normal(0.0, 0.005, 100))
    resid = compute_beta_residual_returns(asset, bench, window=40).dropna()
    assert resid.std() < asset.std()

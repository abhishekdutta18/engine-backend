"""Shared synthetic market data fixtures for deterministic offline tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest


def make_synthetic_ohlcv(n: int = 240, seed: int = 42, drift: float = 0.0005, vol: float = 0.015) -> pd.DataFrame:
    """Generate deterministic synthetic OHLCV bars for testing."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=drift, scale=vol, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n)))
    volume = rng.integers(100_000, 1_000_000, size=n).astype(float)
    start = date(2025, 1, 1)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n)]
    return pd.DataFrame(
        {
            "ts": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    return make_synthetic_ohlcv()

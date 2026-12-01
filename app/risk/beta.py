"""Beta estimation and the breadth-blended effective beta (spec Section 2).

A hard switch to downside beta when breadth turns negative makes the portfolio delta jump at
B = 0 and churns the hedge. The blend here is continuous in breadth, never drops below the
symmetric beta, and keeps a floor of the downside premium in strong tapes.
"""

from __future__ import annotations

import math

import numpy as np

from app.risk.config import BETA_WINDOW, BLUME_WEIGHT, OMEGA_FLOOR, OMEGA_SCALE

MIN_DOWN_DAYS = 20  # fewer index down-days than this makes semi-beta meaningless


def shrink_beta(raw_beta: float) -> float:
    """Blume shrinkage toward 1.0, which corrects the regression-to-the-mean in raw betas."""
    return BLUME_WEIGHT * raw_beta + (1.0 - BLUME_WEIGHT)


def _ols_beta(asset: np.ndarray, index: np.ndarray) -> float:
    var = float(np.var(index, ddof=1))
    if var <= 0.0:
        raise ValueError("index returns have zero variance; beta is undefined")
    return float(np.cov(asset, index, ddof=1)[0, 1] / var)


def estimate_betas(asset_returns: np.ndarray, index_returns: np.ndarray, window: int = BETA_WINDOW) -> tuple[float, float]:
    """Return (shrunk beta, shrunk downside semi-beta) over the last `window` aligned returns.

    Downside semi-beta uses only days with a negative index return.
    """
    asset = np.asarray(asset_returns, dtype=float)
    index = np.asarray(index_returns, dtype=float)
    if asset.shape != index.shape:
        raise ValueError(f"return series must align: {asset.shape} vs {index.shape}")
    if asset.size < window:
        raise ValueError(f"need at least {window} returns, got {asset.size}")
    asset, index = asset[-window:], index[-window:]
    if not (np.isfinite(asset).all() and np.isfinite(index).all()):
        raise ValueError("return series contain NaN or inf")
    down = index < 0.0
    if int(down.sum()) < MIN_DOWN_DAYS:
        raise ValueError(f"need at least {MIN_DOWN_DAYS} index down-days for semi-beta")
    beta = shrink_beta(_ols_beta(asset, index))
    beta_down = shrink_beta(_ols_beta(asset[down], index[down]))
    return beta, beta_down


def downside_weight(breadth: float) -> float:
    """Share of the downside-beta premium to apply: 1 in collapsing breadth, OMEGA_FLOOR when strong."""
    return max(OMEGA_FLOOR, 1.0 / (1.0 + math.exp(breadth / OMEGA_SCALE)))


def effective_beta(beta: float, beta_down: float, breadth: float) -> float:
    """beta + w(B) * max(0, beta_down - beta). Continuous in breadth, never below `beta`."""
    return beta + downside_weight(breadth) * max(0.0, beta_down - beta)

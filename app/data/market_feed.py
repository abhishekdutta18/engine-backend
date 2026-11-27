"""Unified OHLCV market feed router with Upstox V3 primary and yfinance fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from app.data.upstox_feed import UpstoxFeedClient

logger = logging.getLogger(__name__)


def sanitize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce causal OHLCV invariants without backward-fill leakage."""
    if df.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])

    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["volume"] = pd.to_numeric(out.get("volume", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)

    # Drop invalid or non-positive price rows rather than bfill()
    valid = (out["close"] > 0) & (out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0)
    out = out.loc[valid].copy()
    if out.empty:
        return out

    out["high"] = np.maximum(out["high"], np.maximum(out["open"], out["close"]))
    out["low"] = np.minimum(out["low"], np.minimum(out["open"], out["close"]))
    out["ts"] = out["ts"].astype(str)
    out = out.drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    return out[["ts", "open", "high", "low", "close", "volume"]]


class MarketFeedRouter:
    """Routes OHLCV requests to Upstox V3 for NSE/BSE instrument keys or yfinance fallback."""

    def __init__(self, upstox_token: str | None = None) -> None:
        self.upstox = UpstoxFeedClient(access_token=upstox_token)

    @staticmethod
    def is_upstox_instrument(symbol: str) -> bool:
        """Return True if symbol uses Upstox instrument_key format (e.g. NSE_EQ|INE...)."""
        return "|" in symbol

    def fetch_daily(self, symbol: str, lookback_days: int = 365) -> tuple[pd.DataFrame, str]:
        """Fetch daily OHLCV bars and return (sanitized_df, source_name)."""
        if self.is_upstox_instrument(symbol):
            try:
                df = self.upstox.fetch_historical_candles(
                    instrument_key=symbol,
                    unit="days",
                    interval=1,
                    lookback_days=lookback_days,
                )
                clean = sanitize_ohlcv(df)
                if not clean.empty:
                    return clean, "upstox_v3"
            except Exception as exc:
                logger.warning("Upstox fetch failed for %s: %s", symbol, exc)

        # Fallback to yfinance (supports US tickers and NSE .NS / BSE .BO tickers)
        import yfinance as yf

        end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
        start_dt = end_dt - timedelta(days=lookback_days + 10)
        hist = yf.Ticker(symbol).history(start=start_dt.isoformat(), end=end_dt.isoformat(), auto_adjust=True)
        if hist is None or hist.empty:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]), "none"

        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        df = pd.DataFrame(
            {
                "ts": pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d"),
                "open": hist["Open"],
                "high": hist["High"],
                "low": hist["Low"],
                "close": hist["Close"],
                "volume": hist["Volume"],
            }
        )
        return sanitize_ohlcv(df), "yfinance"

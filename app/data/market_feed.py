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

    @staticmethod
    def _parse_timeframe(timeframe: str) -> tuple[str, int, str, int]:
        """Map timeframe string to (upstox_unit, upstox_interval, yf_interval, max_lookback_days)."""
        mapping = {
            "5m": ("minutes", 5, "5m", 30),
            "15m": ("minutes", 15, "15m", 45),
            "1h": ("hours", 1, "1h", 180),
            "1d": ("days", 1, "1d", 3650),
            "1w": ("weeks", 1, "1wk", 3650),
        }
        return mapping.get(timeframe, ("days", 1, "1d", 3650))

    def fetch_bars(self, symbol: str, lookback_days: int = 365, timeframe: str = "1d") -> tuple[pd.DataFrame, str]:
        """Fetch OHLCV bars for any supported timeframe (5m, 15m, 1h, 1d, 1w)."""
        unit, interval, yf_interval, max_lb = self._parse_timeframe(timeframe)
        eff_lookback = min(lookback_days, max_lb)

        if self.is_upstox_instrument(symbol):
            try:
                df = self.upstox.fetch_historical_candles(
                    instrument_key=symbol,
                    unit=unit,
                    interval=interval,
                    lookback_days=eff_lookback,
                )
                clean = sanitize_ohlcv(df)
                if not clean.empty:
                    return clean, "upstox_v3"
            except Exception as exc:
                logger.warning("Upstox fetch failed for %s (%s): %s", symbol, timeframe, exc)

        # Fallback to yfinance (supports US tickers and NSE .NS / BSE .BO tickers)
        import yfinance as yf

        end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
        start_dt = end_dt - timedelta(days=eff_lookback + 10)
        hist = yf.Ticker(symbol).history(
            start=start_dt.isoformat(), end=end_dt.isoformat(), interval=yf_interval, auto_adjust=True
        )
        if hist is None or hist.empty:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]), "none"

        hist = hist.reset_index()
        date_col = "Datetime" if "Datetime" in hist.columns else ("Date" if "Date" in hist.columns else hist.columns[0])
        fmt = "%Y-%m-%d" if timeframe in ("1d", "1w") else "%Y-%m-%d %H:%M"
        df = pd.DataFrame(
            {
                "ts": pd.to_datetime(hist[date_col]).dt.strftime(fmt),
                "open": hist["Open"],
                "high": hist["High"],
                "low": hist["Low"],
                "close": hist["Close"],
                "volume": hist["Volume"],
            }
        )
        return sanitize_ohlcv(df), "yfinance"

    def fetch_daily(self, symbol: str, lookback_days: int = 365) -> tuple[pd.DataFrame, str]:
        """Fetch daily OHLCV bars and return (sanitized_df, source_name)."""
        return self.fetch_bars(symbol, lookback_days=lookback_days, timeframe="1d")

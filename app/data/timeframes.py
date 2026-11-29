"""Timeframe annualisation and instrument classification helpers shared across the engine.

NSE trades 252 sessions a year of 6.25 hours (09:15-15:30 IST); crypto trades 24/7/365.
These constants convert per-bar statistics (volatility, Sharpe) into annual terms.
"""

from __future__ import annotations

NSE_SESSIONS_PER_YEAR = 252
NSE_HOURS_PER_SESSION = 6.25
CRYPTO_DAYS_PER_YEAR = 365

_NSE_BARS_PER_YEAR: dict[str, float] = {
    "1d": float(NSE_SESSIONS_PER_YEAR),
    "1w": 52.0,
    "1h": NSE_SESSIONS_PER_YEAR * NSE_HOURS_PER_SESSION,
    "15m": NSE_SESSIONS_PER_YEAR * NSE_HOURS_PER_SESSION * 4,
    "5m": NSE_SESSIONS_PER_YEAR * NSE_HOURS_PER_SESSION * 12,
}

_CRYPTO_BARS_PER_YEAR: dict[str, float] = {
    "1d": float(CRYPTO_DAYS_PER_YEAR),
    "1w": 52.0,
    "1h": CRYPTO_DAYS_PER_YEAR * 24.0,
    "15m": CRYPTO_DAYS_PER_YEAR * 24.0 * 4,
    "5m": CRYPTO_DAYS_PER_YEAR * 24.0 * 12,
}


def bars_per_year(timeframe: str, is_crypto: bool = False) -> float:
    """Return the number of bars in one trading year for a timeframe and market."""
    table = _CRYPTO_BARS_PER_YEAR if is_crypto else _NSE_BARS_PER_YEAR
    try:
        return table[timeframe]
    except KeyError as exc:
        raise ValueError(f"Unsupported timeframe '{timeframe}'; expected one of {sorted(table)}") from exc


def is_deribit_option(symbol: str) -> bool:
    """True for Deribit option names such as BTC-26MAR27-60000-P (USD-quoted premium)."""
    parts = symbol.split("-")
    return len(parts) == 4 and parts[0] in ("BTC", "ETH") and parts[3] in ("C", "P")


def is_crypto_symbol(symbol: str) -> bool:
    """True for 24/7 crypto spot pairs (e.g. BTC-USD) and Deribit crypto options."""
    return symbol.endswith("-USD") or is_deribit_option(symbol)


def instrument_currency(symbol: str) -> str:
    """Quote currency of an instrument's price: USD for crypto spot/options, INR otherwise."""
    return "USD" if is_crypto_symbol(symbol) else "INR"

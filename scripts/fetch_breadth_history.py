"""CLI: load NIFTY 500 end-of-day history into the `universe_eod` table for breadth / regime signals.

Writes through UniverseStore only, never StorageManager.upsert_bars, so a 500-symbol backfill
does not land in `feed_buffer` and trigger retraining.

Survivorship caveat: the constituent list is today's. Stocks that left the index (often after
falling) are missing from history, which biases historical participation upward.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings
from app.regime.store import INDEX_SYMBOL, VIX_SYMBOL, UniverseStore

CONSTITUENTS_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
BENCHMARKS = {"^NSEI": INDEX_SYMBOL, "^INDIAVIX": VIX_SYMBOL}
BATCH_SIZE = 100
USER_AGENT = "Mozilla/5.0 (engine-backend breadth backfill)"


def load_constituents(source: str) -> dict[str, str]:
    """Map Yahoo ticker -> store key (NSE_EQ|ISIN, matching the Upstox instrument keys)."""
    if source.startswith("http"):
        req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8")
        frame = pd.read_csv(io.StringIO(text))
    else:
        frame = pd.read_csv(source)
    missing = {"Symbol", "ISIN Code"} - set(frame.columns)
    if missing:
        raise ValueError(f"constituent file lacks columns {sorted(missing)}")
    frame = frame.dropna(subset=["Symbol", "ISIN Code"])
    return {f"{sym.strip()}.NS": f"NSE_EQ|{isin.strip()}" for sym, isin in zip(frame["Symbol"], frame["ISIN Code"])}


def download(tickers: list[str], period: str) -> pd.DataFrame:
    """Long-form (ts, ticker, close, volume) for `tickers`; split/dividend-adjusted closes."""
    import yfinance as yf  # deferred: only this CLI needs it

    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, group_by="column",
                      progress=False, threads=True)
    if raw.empty:
        return pd.DataFrame(columns=["ts", "ticker", "close", "volume"])
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(tickers, axis=1)
    volumes = raw["Volume"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Volume"]].set_axis(tickers, axis=1)
    long = closes.stack().rename("close").to_frame().join(volumes.stack().rename("volume"))
    long = long.reset_index()
    long.columns = ["ts", "ticker", "close", "volume"]
    long["volume"] = long["volume"].fillna(0.0)
    return long[(long["close"] > 0) & long["close"].notna()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill NIFTY 500 EOD history for regime signals.")
    parser.add_argument("--constituents", default=CONSTITUENTS_URL, help="CSV path or URL (NSE index list format)")
    parser.add_argument("--period", default="5y", help="yfinance period, e.g. 2y, 5y, max")
    parser.add_argument("--db", default=None, help="SQLite path (default: ENGINE_DB_PATH)")
    args = parser.parse_args()

    store = UniverseStore(Path(args.db) if args.db else load_settings().db_path)
    mapping = {**load_constituents(args.constituents), **BENCHMARKS}
    tickers = sorted(mapping)
    total, empty = 0, []
    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start:start + BATCH_SIZE]
        long = download(batch, args.period)
        empty.extend(sorted(set(batch) - set(long["ticker"])))
        if long.empty:
            continue
        rows = long.assign(symbol=long["ticker"].map(mapping))[["ts", "symbol", "close", "volume"]]
        total += store.upsert_eod(rows)
        print(f"batch {start // BATCH_SIZE + 1}: {len(batch)} tickers, {len(rows)} rows", flush=True)
    print(f"done: {total} rows, {len(tickers) - len(empty)}/{len(tickers)} tickers with data")
    if empty:
        print(f"no data for {len(empty)}: {', '.join(empty[:20])}{' ...' if len(empty) > 20 else ''}")


if __name__ == "__main__":
    main()

"""CLI: load NIFTY 500 end-of-day history into the `universe_eod` table for breadth / regime signals.

Run daily with the full --period (deploy/engine-breadth.timer): adjusted closes are rescaled
back through history on every split or dividend, so topping up only recent days would leave a
fake price jump at the top-up boundary. Exits non-zero when coverage is thin or a benchmark is
missing, so a failed refresh shows up as a failed systemd unit instead of silently stale data.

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
MIN_TICKER_COVERAGE = 0.90
USER_AGENT = "Mozilla/5.0 (engine-backend breadth backfill)"


def _download_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _parse_constituents(text: str) -> dict[str, str]:
    """Map Yahoo ticker -> store key (NSE_EQ|ISIN, matching the Upstox instrument keys)."""
    frame = pd.read_csv(io.StringIO(text))
    missing = {"Symbol", "ISIN Code"} - set(frame.columns)
    if missing:
        raise ValueError(f"constituent file lacks columns {sorted(missing)}")
    frame = frame.dropna(subset=["Symbol", "ISIN Code"])
    mapping = {f"{sym.strip()}.NS": f"NSE_EQ|{isin.strip()}" for sym, isin in zip(frame["Symbol"], frame["ISIN Code"])}
    if not mapping:
        raise ValueError("constituent file has no rows")
    return mapping


def resolve_constituents(source: str, cache_path: Path | None = None) -> dict[str, str]:
    """Read the list from a path or URL. For a URL, refresh `cache_path` on success and fall back to it
    when NSE refuses the request (it blocks cloud IPs intermittently)."""
    if not source.startswith("http"):
        return _parse_constituents(Path(source).read_text())
    try:
        text = _download_text(source)
        mapping = _parse_constituents(text)
    except (OSError, ValueError) as exc:
        if cache_path is None or not cache_path.exists():
            raise
        print(f"warning: constituent download failed ({exc}); using cached {cache_path}", file=sys.stderr)
        return _parse_constituents(cache_path.read_text())
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text)
    return mapping


def coverage_problems(with_data: int, total: int, missing: list[str]) -> list[str]:
    """Reasons to fail the run: thin coverage, or a benchmark the regime maths depends on is missing."""
    problems = []
    if total and with_data / total < MIN_TICKER_COVERAGE:
        problems.append(f"coverage {with_data}/{total} below {MIN_TICKER_COVERAGE:.0%}")
    problems.extend(f"benchmark {t} returned no data" for t in BENCHMARKS if t in missing)
    return problems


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
    parser.add_argument("--constituents-cache", default=None,
                        help="Where to keep the last good constituent list (used when the download fails)")
    args = parser.parse_args()

    store = UniverseStore(Path(args.db) if args.db else load_settings().db_path)
    cache = Path(args.constituents_cache) if args.constituents_cache else None
    mapping = {**resolve_constituents(args.constituents, cache), **BENCHMARKS}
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
    problems = coverage_problems(len(tickers) - len(empty), len(tickers), empty)
    if problems:
        sys.exit("refresh incomplete: " + "; ".join(problems))


if __name__ == "__main__":
    main()

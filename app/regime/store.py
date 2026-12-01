"""End-of-day universe store for breadth (spec Section 1.1, Tier A).

A dedicated table, deliberately separate from `ohlcv_bars`: writing 500 symbols of history
through StorageManager.upsert_bars would also fill `feed_buffer` and trigger model retraining
across the whole universe.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_SYMBOL = "NSE_INDEX|Nifty 50"
VIX_SYMBOL = "NSE_INDEX|India VIX"
NON_STOCK_SYMBOLS = frozenset({INDEX_SYMBOL, VIX_SYMBOL})
REQUIRED_COLUMNS = ("ts", "symbol", "close", "volume")

SCHEMA = """
CREATE TABLE IF NOT EXISTS universe_eod (
    symbol TEXT NOT NULL,
    ts TEXT NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    PRIMARY KEY (symbol, ts)
)
"""
META_SCHEMA = """
CREATE TABLE IF NOT EXISTS universe_meta (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL
)
"""


@dataclass(frozen=True)
class UniversePanel:
    closes: pd.DataFrame  # date x stock symbol
    volumes: pd.DataFrame
    index_close: pd.Series  # empty when the benchmark is not stored
    vix: pd.Series  # empty when VIX is not stored


class UniverseStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(SCHEMA)
            conn.execute(META_SCHEMA)

    def data_version(self) -> int:
        """Counter bumped in the same transaction as every write: an O(1) "has the data changed?" check."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM universe_meta WHERE key = 'data_version'").fetchone()
        return int(row[0]) if row else 0

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def upsert_eod(self, rows: pd.DataFrame) -> int:
        """Insert or replace (ts, symbol, close, volume) rows. Rejects the whole batch on bad data."""
        missing = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        df = rows.loc[:, list(REQUIRED_COLUMNS)].copy()
        df["ts"] = pd.to_datetime(df["ts"]).dt.strftime("%Y-%m-%d")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        bad = ~np.isfinite(df["close"]) | (df["close"] <= 0) | (df["volume"] < 0) | df["symbol"].isna()
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows with non-positive/non-finite close, negative volume or no symbol")
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO universe_eod(symbol, ts, close, volume) VALUES (?, ?, ?, ?)",
                df[["symbol", "ts", "close", "volume"]].itertuples(index=False, name=None),
            )
            conn.execute(
                "INSERT INTO universe_meta(key, value) VALUES ('data_version', 1) "
                "ON CONFLICT(key) DO UPDATE SET value = value + 1"
            )
        return len(df)

    def load_panel(self, since: str | None = None) -> UniversePanel:
        query = "SELECT symbol, ts, close, volume FROM universe_eod"
        params: tuple[str, ...] = ()
        if since is not None:
            query += " WHERE ts >= ?"
            params = (since,)
        with self._connect() as conn:
            long = pd.read_sql_query(query, conn, params=params)
        if long.empty:
            empty = pd.DataFrame()
            return UniversePanel(empty, empty, pd.Series(dtype=float), pd.Series(dtype=float))
        long["ts"] = pd.to_datetime(long["ts"])
        closes = long.pivot(index="ts", columns="symbol", values="close").sort_index()
        volumes = long.pivot(index="ts", columns="symbol", values="volume").reindex_like(closes)
        stock_cols = [c for c in closes.columns if c not in NON_STOCK_SYMBOLS]
        series = lambda sym: closes[sym].dropna() if sym in closes.columns else pd.Series(dtype=float)
        return UniversePanel(
            closes=closes[stock_cols],
            volumes=volumes[stock_cols],
            index_close=series(INDEX_SYMBOL),
            vix=series(VIX_SYMBOL),
        )

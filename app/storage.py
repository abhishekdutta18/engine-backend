"""SQLite persistence for OHLCV bars, feed buffer, model artifacts, and drift logs."""

from __future__ import annotations

import json
import pickle
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


class StorageManager:
    """Thread-safe SQLite storage backend for the quantitative engine."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS ohlcv_bars (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'unknown',
                    UNIQUE(symbol, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_ts ON ohlcv_bars(symbol, ts);

                CREATE TABLE IF NOT EXISTS feed_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    processed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    model_blob BLOB NOT NULL,
                    metrics_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_model_symbol_horizon
                    ON model_artifacts(symbol, horizon, id DESC);

                CREATE TABLE IF NOT EXISTS forecast_cache (
                    symbol TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    as_of_ts TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, horizon)
                );

                CREATE TABLE IF NOT EXISTS drift_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    psi REAL NOT NULL,
                    ks_pvalue REAL NOT NULL,
                    triggered_retrain INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_bars(self, symbol: str, df: pd.DataFrame, source: str = "unknown") -> int:
        """Insert or update OHLCV bars and record new entries in the feed buffer."""
        if df.empty:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        buffer_rows = []
        for _, row in df.iterrows():
            ts_str = str(row["ts"])
            rows.append(
                (
                    symbol,
                    ts_str,
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    float(row.get("volume", 0.0)),
                    source,
                )
            )
            buffer_rows.append((symbol, ts_str, now))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv_bars(symbol, ts, open, high, low, close, volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, ts) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    source=excluded.source
                """,
                rows,
            )
            conn.executemany(
                "INSERT INTO feed_buffer(symbol, ts, processed, created_at) VALUES (?, ?, 0, ?)",
                buffer_rows,
            )
        return len(rows)

    def load_bars(self, symbol: str, limit: int | None = None, end_ts: str | None = None) -> pd.DataFrame:
        """Load OHLCV bars ordered chronologically, optionally capped at end_ts."""
        query = "SELECT ts, open, high, low, close, volume, source FROM ohlcv_bars WHERE symbol = ?"
        params: list[Any] = [symbol]
        if end_ts is not None:
            query += " AND ts <= ?"
            params.append(end_ts)
        query += " ORDER BY ts ASC"
        if limit is not None:
            query = f"SELECT * FROM ({query} ORDER BY ts DESC LIMIT ?) ORDER BY ts ASC"
            # Replace inner ORDER BY cleanly by building explicit subquery
            sub = "SELECT ts, open, high, low, close, volume, source FROM ohlcv_bars WHERE symbol = ?"
            sub_params: list[Any] = [symbol]
            if end_ts is not None:
                sub += " AND ts <= ?"
                sub_params.append(end_ts)
            sub += " ORDER BY ts DESC LIMIT ?"
            sub_params.append(limit)
            query = f"SELECT * FROM ({sub}) ORDER BY ts ASC"
            params = sub_params

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        if not rows:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "source"])
        return pd.DataFrame([dict(r) for r in rows])

    def pending_buffer_count(self, symbol: str) -> int:
        """Return count of unprocessed feed events for a symbol."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feed_buffer WHERE symbol = ? AND processed = 0",
                (symbol,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def mark_buffer_processed(self, symbol: str) -> None:
        """Mark all pending feed buffer entries as processed for a symbol."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE feed_buffer SET processed = 1 WHERE symbol = ? AND processed = 0",
                (symbol,),
            )

    def save_model(
        self, symbol: str, horizon: int, artifact: Any, metrics: dict[str, Any], activate: bool = True
    ) -> int:
        """Persist trained model bundle and training metrics, optionally promoting it active."""
        blob = pickle.dumps(artifact)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if activate:
                conn.execute(
                    "UPDATE model_artifacts SET is_active = 0 WHERE symbol = ? AND horizon = ?",
                    (symbol, horizon),
                )
                conn.execute(
                    "DELETE FROM forecast_cache WHERE symbol = ? AND horizon = ?",
                    (symbol, horizon),
                )
            cur = conn.execute(
                """
                INSERT INTO model_artifacts(symbol, horizon, model_blob, metrics_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (symbol, horizon, blob, json.dumps(metrics), int(activate), now),
            )
            return int(cur.lastrowid or 0)

    def load_latest_model(self, symbol: str, horizon: int) -> tuple[Any, dict[str, Any]] | None:
        """Load the active (or most recent) trained model artifact and metrics."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT model_blob, metrics_json FROM model_artifacts
                WHERE symbol = ? AND horizon = ?
                ORDER BY is_active DESC, id DESC LIMIT 1
                """,
                (symbol, horizon),
            ).fetchone()
        if not row:
            return None
        return pickle.loads(row["model_blob"]), json.loads(row["metrics_json"])

    def rollback_model(self, symbol: str, horizon: int) -> dict[str, Any]:
        """Activate the previous model version for (symbol, horizon)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, is_active, metrics_json, created_at FROM model_artifacts
                WHERE symbol = ? AND horizon = ?
                ORDER BY id DESC LIMIT 2
                """,
                (symbol, horizon),
            ).fetchall()
            if len(rows) < 2:
                raise ValueError(f"No previous model version available to rollback for {symbol}")
            target_id = int(rows[1]["id"])
            conn.execute(
                "UPDATE model_artifacts SET is_active = 0 WHERE symbol = ? AND horizon = ?",
                (symbol, horizon),
            )
            conn.execute("UPDATE model_artifacts SET is_active = 1 WHERE id = ?", (target_id,))
            conn.execute(
                "DELETE FROM forecast_cache WHERE symbol = ? AND horizon = ?",
                (symbol, horizon),
            )
            return {
                "status": "rolled_back",
                "active_model_id": target_id,
                "metrics": json.loads(rows[1]["metrics_json"]),
            }

    def get_forecast_cache(self, symbol: str, horizon: int, as_of_ts: str) -> dict[str, Any] | None:
        """Return cached forecast payload if it matches the latest bar timestamp."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM forecast_cache
                WHERE symbol = ? AND horizon = ? AND as_of_ts = ?
                """,
                (symbol, horizon, as_of_ts),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def set_forecast_cache(self, symbol: str, horizon: int, as_of_ts: str, payload: dict[str, Any]) -> None:
        """Upsert forecast cache entry for (symbol, horizon)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO forecast_cache(symbol, horizon, as_of_ts, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, horizon) DO UPDATE SET
                    as_of_ts=excluded.as_of_ts,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (symbol, horizon, as_of_ts, json.dumps(payload), now),
            )

    def log_drift(self, symbol: str, psi: float, ks_pvalue: float, triggered_retrain: bool) -> None:
        """Record a drift check outcome."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO drift_events(symbol, psi, ks_pvalue, triggered_retrain, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (symbol, float(psi), float(ks_pvalue), int(triggered_retrain), now),
            )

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

from app.errors import DuplicateOrderError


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

                CREATE TABLE IF NOT EXISTS prediction_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    as_of_ts TEXT NOT NULL,
                    raw_mean REAL NOT NULL,
                    raw_var REAL NOT NULL,
                    reconciled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(symbol, horizon, as_of_ts)
                );
                CREATE INDEX IF NOT EXISTS idx_pred_log_sym
                    ON prediction_log(symbol, horizon, reconciled);

                CREATE TABLE IF NOT EXISTS adaptive_state (
                    symbol TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    bias REAL NOT NULL DEFAULT 0.0,
                    var_scale REAL NOT NULL DEFAULT 1.0,
                    n_reconciled INTEGER NOT NULL DEFAULT 0,
                    last_error REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, horizon)
                );

                CREATE TABLE IF NOT EXISTS paper_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_price REAL NOT NULL,
                    position_size_pct REAL NOT NULL DEFAULT 0.0,
                    confidence_pct INTEGER NOT NULL DEFAULT 50,
                    z_score REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    exit_price REAL,
                    realized_return_pct REAL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_paper_trades_status
                    ON paper_trades(status, id DESC);

                CREATE TABLE IF NOT EXISTS llm_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    scored_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    signal_value REAL NOT NULL DEFAULT 0.0,
                    veto_flag INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    rationale TEXT NOT NULL DEFAULT '',
                    ttl_expiry TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_llm_signals_sym_time
                    ON llm_signals(symbol, ingested_at DESC);

                CREATE TABLE IF NOT EXISTS algo_order_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    instrument_token TEXT NOT NULL,
                    transaction_type TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    planned_stop_loss REAL,
                    planned_target REAL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    broker_response_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_flags (
                    name TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_snapshots (
                    symbol TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, session_date)
                );
                """
            )
            self._migrate_paper_trades_currency(conn)

    @staticmethod
    def _migrate_paper_trades_currency(conn: sqlite3.Connection) -> None:
        """Add the `currency` column to pre-existing paper_trades tables (idempotent)."""
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(paper_trades)").fetchall()}
        if "currency" not in cols:
            conn.execute("ALTER TABLE paper_trades ADD COLUMN currency TEXT NOT NULL DEFAULT 'INR'")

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

    def log_prediction(self, symbol: str, horizon: int, as_of_ts: str, raw_mean: float, raw_var: float) -> None:
        """Record an un-reconciled prediction for future Adaptive Alpha auto-correction."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO prediction_log(symbol, horizon, as_of_ts, raw_mean, raw_var, reconciled, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (symbol, horizon, as_of_ts, float(raw_mean), float(raw_var), now),
            )

    def load_pending_predictions(self, symbol: str, horizon: int) -> list[dict[str, Any]]:
        """Load un-reconciled predictions for (symbol, horizon)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, as_of_ts, raw_mean, raw_var FROM prediction_log
                WHERE symbol = ? AND horizon = ? AND reconciled = 0
                ORDER BY as_of_ts ASC
                """,
                (symbol, horizon),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_predictions_reconciled(self, pred_ids: list[int]) -> None:
        """Mark reconciled prediction_log rows."""
        if not pred_ids:
            return
        with self._connect() as conn:
            conn.executemany("UPDATE prediction_log SET reconciled = 1 WHERE id = ?", [(i,) for i in pred_ids])

    def load_adaptive_state(self, symbol: str, horizon: int) -> dict[str, Any]:
        """Load Adaptive Alpha state for (symbol, horizon)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT bias, var_scale, n_reconciled, last_error FROM adaptive_state WHERE symbol = ? AND horizon = ?",
                (symbol, horizon),
            ).fetchone()
        if not row:
            return {"bias": 0.0, "var_scale": 1.0, "n_reconciled": 0, "last_error": 0.0}
        return dict(row)

    def save_adaptive_state(
        self, symbol: str, horizon: int, bias: float, var_scale: float, n_reconciled: int, last_error: float
    ) -> None:
        """Persist updated Adaptive Alpha state."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adaptive_state(symbol, horizon, bias, var_scale, n_reconciled, last_error, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, horizon) DO UPDATE SET
                    bias=excluded.bias,
                    var_scale=excluded.var_scale,
                    n_reconciled=excluded.n_reconciled,
                    last_error=excluded.last_error,
                    updated_at=excluded.updated_at
                """,
                (symbol, horizon, float(bias), float(var_scale), int(n_reconciled), float(last_error), now),
            )

    def log_paper_trade(
        self,
        symbol: str,
        timeframe: str,
        horizon: int,
        action: str,
        entry_price: float,
        stop_loss: float,
        target_price: float,
        position_size_pct: float,
        confidence_pct: int,
        z_score: float,
        notes: str = "",
        currency: str = "INR",
    ) -> dict[str, Any]:
        """Insert a paper trade entry into the journal and return the created record."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_trades(
                    symbol, timeframe, horizon, action, entry_price, stop_loss, target_price,
                    position_size_pct, confidence_pct, z_score, status, opened_at, notes, currency
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
                """,
                (
                    symbol,
                    timeframe,
                    int(horizon),
                    action,
                    float(entry_price),
                    float(stop_loss),
                    float(target_price),
                    float(position_size_pct),
                    int(confidence_pct),
                    float(z_score),
                    now,
                    notes,
                    currency,
                ),
            )
            row = conn.execute("SELECT * FROM paper_trades WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)

    def list_paper_trades(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Return paper trades ordered newest-first."""
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM paper_trades WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM paper_trades ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def close_paper_trade(
        self, trade_id: int, status: str, exit_price: float, realized_return_pct: float
    ) -> bool:
        """Atomically close an OPEN paper trade with realized outcome."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE paper_trades
                SET status = ?, exit_price = ?, realized_return_pct = ?, closed_at = ?
                WHERE id = ? AND status = 'OPEN'
                """,
                (status, float(exit_price), float(realized_return_pct), now, int(trade_id)),
            )
            return cur.rowcount > 0

    def save_llm_signal(
        self,
        symbol: str,
        published_at: str,
        ingested_at: str,
        scored_at: str,
        model: str,
        signal_value: float,
        veto_flag: bool,
        confidence: float,
        rationale: str,
        ttl_expiry: str,
    ) -> dict[str, Any]:
        """Persist a timestamped asynchronous Groq LLM signal record."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO llm_signals(
                    symbol, published_at, ingested_at, scored_at, model,
                    signal_value, veto_flag, confidence, rationale, ttl_expiry
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    published_at,
                    ingested_at,
                    scored_at,
                    model,
                    float(signal_value),
                    1 if veto_flag else 0,
                    float(confidence),
                    rationale,
                    ttl_expiry,
                ),
            )
            row = conn.execute("SELECT * FROM llm_signals WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)

    def load_active_llm_signal(self, symbol: str, as_of_utc: str | None = None) -> dict[str, Any] | None:
        """Load the latest active directional signal, with any active veto layered on top.

        Point-in-time: only rows with ingested_at <= as_of_utc < ttl_expiry are considered. The veto is
        looked up independently, so a newer benign headline can never cancel an unexpired veto_flag=1 row.
        """
        now_iso = as_of_utc or datetime.now(timezone.utc).isoformat()
        active_clause = "symbol = ? AND ingested_at <= ? AND ttl_expiry > ?"
        params = (symbol, now_iso, now_iso)
        with self._connect() as conn:
            latest = conn.execute(
                f"SELECT * FROM llm_signals WHERE {active_clause} ORDER BY ingested_at DESC, id DESC LIMIT 1",
                params,
            ).fetchone()
            veto = conn.execute(
                f"SELECT * FROM llm_signals WHERE {active_clause} AND veto_flag = 1 "
                "ORDER BY ttl_expiry DESC, id DESC LIMIT 1",
                params,
            ).fetchone()
        if latest is None:
            return None
        record = dict(latest)
        if veto is None or int(record.get("veto_flag", 0)) == 1:
            return record
        veto_row = dict(veto)
        return {
            **record,
            "veto_flag": 1,
            "veto_signal_id": veto_row["id"],
            "veto_rationale": veto_row["rationale"],
            "veto_ingested_at": veto_row["ingested_at"],
            "veto_ttl_expiry": veto_row["ttl_expiry"],
        }

    def list_llm_signals(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent Groq LLM sidecar signals newest-first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM llm_signals ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def reserve_algo_order(
        self,
        idempotency_key: str,
        payload: dict[str, Any],
        planned_stop_loss: float | None = None,
        planned_target: float | None = None,
    ) -> dict[str, Any]:
        """Atomically claim an idempotency key before a live order is sent; raise on reuse."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO algo_order_audit(
                        idempotency_key, instrument_token, transaction_type, quantity, payload_json,
                        planned_stop_loss, planned_target, status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                    """,
                    (
                        idempotency_key,
                        str(payload["instrument_token"]),
                        str(payload["transaction_type"]),
                        int(payload["quantity"]),
                        json.dumps(payload),
                        planned_stop_loss,
                        planned_target,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    "SELECT * FROM algo_order_audit WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                raise DuplicateOrderError(idempotency_key, self._audit_row(existing)) from None
            row = conn.execute("SELECT * FROM algo_order_audit WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._audit_row(row)

    def finalize_algo_order(self, audit_id: int, status: str, broker_response: dict[str, Any] | None) -> None:
        """Record the broker outcome (SUBMITTED / FAILED) for a reserved order."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE algo_order_audit SET status = ?, broker_response_json = ?, updated_at = ? WHERE id = ?",
                (status, json.dumps(broker_response) if broker_response is not None else None, now, int(audit_id)),
            )

    @staticmethod
    def _audit_row(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            return {}
        out = dict(row)
        out["payload"] = json.loads(out.pop("payload_json"))
        raw_resp = out.pop("broker_response_json", None)
        out["broker_response"] = json.loads(raw_resp) if raw_resp else None
        return out

    def upsert_live_snapshots(self, snapshots: dict[str, dict[str, Any]]) -> int:
        """Persist partial intraday session bars separately from completed historical candles."""
        if not snapshots:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                sym,
                str(bar["session_date"]),
                float(bar["open"]),
                float(bar["high"]),
                float(bar["low"]),
                float(bar["close"]),
                float(bar.get("volume") or 0.0),
                now,
            )
            for sym, bar in snapshots.items()
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO live_snapshots(symbol, session_date, open, high, low, close, volume, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, session_date) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume, updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def load_live_snapshot(self, symbol: str) -> dict[str, Any] | None:
        """Return the most recent persisted intraday snapshot for a symbol."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM live_snapshots WHERE symbol = ? ORDER BY session_date DESC LIMIT 1", (symbol,)
            ).fetchone()
        return dict(row) if row else None

    def get_runtime_flag(self, name: str, default: str = "") -> str:
        """Read a cross-process runtime flag (e.g. the trading kill switch)."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM runtime_flags WHERE name = ?", (name,)).fetchone()
        return str(row["value"]) if row else default

    def set_runtime_flag(self, name: str, value: str) -> None:
        """Upsert a cross-process runtime flag; visible to every process sharing this DB immediately."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runtime_flags(name, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (name, value, now),
            )

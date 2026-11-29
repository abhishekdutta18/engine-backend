"""Paper journal: trade logging, stop/target reconciliation, live-tick mark-to-market and persistence."""

from __future__ import annotations

import logging
import logging
import re
import time
from typing import Any

import pandas as pd

from app.data.crypto_feed import fetch_deribit_instrument_price
from app.data.timeframes import instrument_currency
from app.engine.base import EngineState
from app.engine.constants import TICK_RECONCILE_INTERVAL_SEC
from app.paper_fills import evaluate_bar_exit, evaluate_tick_exit, realized_return_pct
from app.schemas import PaperTradeRequest

logger = logging.getLogger(__name__)


class JournalMixin(EngineState):
    """Paper journal: trade logging, stop/target reconciliation, live-tick mark-to-market and persistence."""

    def record_paper_trade(self, req: PaperTradeRequest) -> dict[str, Any]:
        """Record a triggered directional decision in the Paper Trade Journal."""
        if req.action.strip().upper() == "HOLD":
            raise ValueError("Cannot log HOLD decision to Paper Journal; only directional signals allowed")
        return self.storage.log_paper_trade(
            symbol=req.symbol,
            timeframe=req.timeframe,
            horizon=req.horizon,
            action=req.action,
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            target_price=req.target_price,
            position_size_pct=req.position_size_pct,
            confidence_pct=req.confidence_pct,
            z_score=req.z_score,
            notes=req.notes,
            currency=req.currency or instrument_currency(req.symbol),
        )

    @staticmethod
    def _trade_notional_inr(trade: dict[str, Any], default_budget: float = 100000.0) -> float:
        notes = str(trade.get("notes") or "")
        m = re.search(r"alloc_inr=([0-9]+(?:\.[0-9]+)?)", notes)
        if m:
            return float(m.group(1))
        size_pct = float(trade.get("position_size_pct") or 0.0)
        return default_budget * (max(size_pct, 5.0) / 100.0)

    def _latest_ltp_for_trade(self, symbol: str, timeframe: str) -> float | None:
        ticks = self.tick_aggregator.get_ticks(symbol=symbol, limit=1).get(symbol) or []
        if ticks:
            return float(ticks[0]["ltp"])
        if symbol.startswith(("BTC-", "ETH-")) and (symbol.endswith("-C") or symbol.endswith("-P")):
            try:
                return fetch_deribit_instrument_price(symbol)
            except Exception:
                return None
        snap = self.storage.load_live_snapshot(symbol)
        latest_bar = self.storage.load_bars(self._storage_symbol(symbol, timeframe), limit=1)
        latest_bar_day = str(latest_bar["ts"].iloc[-1])[:10] if not latest_bar.empty else ""
        if snap is not None and str(snap["session_date"]) >= latest_bar_day:
            return float(snap["close"])
        if symbol.startswith("NSE_FO|") and self.settings.upstox_access_token:
            try:
                for q in self.feed_router.upstox.fetch_market_quote([symbol]).values():
                    lp = float(q.get("last_price") or 0.0)
                    if lp > 0:
                        return lp
            except Exception as exc:
                logger.debug("Option quote unavailable for %s: %s", symbol, exc)
        if not latest_bar.empty:
            return float(latest_bar["close"].iloc[-1])
        return None

    def get_paper_journal(self, status: str | None = None, limit: int = 100) -> dict[str, Any]:
        """Return paper trades with live tick mark-to-market unrealized and realized P&L."""
        trades = self.storage.list_paper_trades(status=status, limit=limit)
        closed = [t for t in trades if t["status"] in ("TARGET_HIT", "SL_HIT", "CLOSED")]
        hits = [t for t in closed if t["status"] == "TARGET_HIT"]
        sl_hits = [t for t in closed if t["status"] == "SL_HIT"]
        open_count = sum(1 for t in trades if t["status"] == "OPEN")
        win_rate = round((len(hits) / len(closed)) * 100.0, 2) if closed else 0.0
        avg_ret = (
            round(sum(float(t.get("realized_return_pct") or 0.0) for t in closed) / len(closed), 2)
            if closed
            else 0.0
        )

        total_realized_pnl = 0.0
        total_unrealized_pnl = 0.0
        for t in trades:
            notional = self._trade_notional_inr(t)
            if t["status"] == "OPEN":
                ltp = self._latest_ltp_for_trade(t["symbol"], t["timeframe"])
                if ltp is not None and float(t["entry_price"]) > 0:
                    entry = float(t["entry_price"])
                    is_long = float(t["target_price"]) >= entry
                    ret_pct = ((ltp / entry) - 1.0) * 100.0 if is_long else ((entry - ltp) / entry) * 100.0
                    pnl_inr = notional * (ret_pct / 100.0)
                    t["ltp"] = round(ltp, 2)
                    t["unrealized_return_pct"] = round(ret_pct, 2)
                    t["unrealized_pnl_inr"] = round(pnl_inr, 2)
                    total_unrealized_pnl += pnl_inr
            elif t.get("realized_return_pct") is not None:
                pnl_inr = notional * (float(t["realized_return_pct"]) / 100.0)
                t["realized_pnl_inr"] = round(pnl_inr, 2)
                total_realized_pnl += pnl_inr

        return {
            "summary": {
                "total": len(trades),
                "open_count": open_count,
                "closed_count": len(closed),
                "target_hits": len(hits),
                "sl_hits": len(sl_hits),
                "win_rate_pct": win_rate,
                "avg_return_pct": avg_ret,
                "total_realized_pnl_inr": round(total_realized_pnl, 2),
                "total_unrealized_pnl_inr": round(total_unrealized_pnl, 2),
                "net_pnl_inr": round(total_realized_pnl + total_unrealized_pnl, 2),
            },
            "trades": trades,
        }

    def reconcile_paper_trades(self, symbol: str | None = None) -> dict[str, Any]:
        """Check open paper trades against OHLCV bars and live buffered ticks for Target/SL hits."""
        open_trades = self.storage.list_paper_trades(status="OPEN", limit=200)
        reconciled = 0
        for t in open_trades:
            if symbol and t["symbol"] != symbol:
                continue
            exit_info = self._find_trade_exit(t)
            if exit_info is None:
                continue
            status, fill = exit_info
            entry = float(t["entry_price"])
            is_long = float(t["target_price"]) >= entry
            ret_pct = realized_return_pct(entry, fill, is_long, self._round_trip_cost_bps())
            if self.storage.close_paper_trade(t["id"], status, round(fill, 6), round(ret_pct, 2)):
                reconciled += 1

        journal = self.get_paper_journal()
        journal["reconciled_now"] = reconciled
        return journal

    def _find_trade_exit(self, trade: dict[str, Any]) -> tuple[str, float] | None:
        """First stop/target event after entry: live ticks first, then post-entry OHLCV bars."""
        entry = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tgt = float(trade["target_price"])
        is_long = tgt >= entry
        open_utc = pd.to_datetime(trade["opened_at"], utc=True, errors="coerce")

        live_ticks = self.tick_aggregator.get_ticks(symbol=trade["symbol"], limit=50).get(trade["symbol"]) or []
        for tk in reversed(live_ticks):  # oldest first
            tk_utc = pd.to_datetime(tk.get("ts"), utc=True, errors="coerce")
            if pd.isna(open_utc) or pd.isna(tk_utc) or tk_utc < open_utc:
                continue
            hit = evaluate_tick_exit(float(tk["ltp"]), sl, tgt, is_long)
            if hit is not None:
                return hit

        df = self.storage.load_bars(self._storage_symbol(trade["symbol"], trade["timeframe"]), limit=60)
        if df.empty:
            return None
        if trade["timeframe"] == "1d":
            # Strictly after the entry session: the entry day's high/low may predate the fill time,
            # so same-day exits are only taken from timestamp-filtered live ticks above.
            open_date = str(trade["opened_at"])[:10]
            post_entry = df[df["ts"].astype(str).str[:10] > open_date]
        else:
            if pd.isna(open_utc):
                return None
            bar_utc = pd.to_datetime(df["ts"], utc=True, errors="coerce")
            post_entry = df[bar_utc >= open_utc]

        for _, bar in post_entry.iterrows():
            hit = evaluate_bar_exit(
                float(bar["open"]), float(bar["high"]), float(bar["low"]), sl, tgt, is_long
            )
            if hit is not None:
                return hit
        return None

    def ingest_ticks(self, feeds: dict[str, Any]) -> dict[str, Any]:
        """Ingest decoded feeds into the in-memory tick buffer, then flush snapshots (throttled reconcile).

        Partial intraday bars go to `live_snapshots`, never to `ohlcv_bars`/`feed_buffer`, so completed
        historical candles are not overwritten and ticks never count toward retraining thresholds.
        """
        bars_by_sym = self.tick_aggregator.ingest_feeds(feeds)
        snapshots = {
            sym: {"session_date": str(df["ts"].iloc[0]), **df.iloc[0].drop(labels=["ts"]).to_dict()}
            for sym, df in bars_by_sym.items()
        }
        self.storage.upsert_live_snapshots(snapshots)
        self._maybe_reconcile_from_ticks()
        return {"symbols": list(bars_by_sym.keys()), "upserted": {sym: 1 for sym in snapshots}}

    def flush_live_state(self) -> dict[str, Any]:
        """Persist all current in-memory session snapshots and reconcile paper trades (run off-loop)."""
        with self._flush_lock:
            snapshots = self.tick_aggregator.snapshot_bars()
            persisted = self.storage.upsert_live_snapshots(snapshots)
            reconciled = self._maybe_reconcile_from_ticks(force=True)
        return {"snapshots": persisted, "reconciled_now": reconciled}

    def _maybe_reconcile_from_ticks(self, force: bool = False) -> int:
        now = time.monotonic()
        if not force and now - self._last_tick_reconcile_ts < TICK_RECONCILE_INTERVAL_SEC:
            return 0
        self._last_tick_reconcile_ts = now
        return int(self.reconcile_paper_trades().get("reconciled_now", 0))

    def get_live_ticks(self, symbol: str | None = None, limit: int = 100) -> dict[str, Any]:
        """Return buffered WebSocket ticks, falling back to live Upstox quote snapshot if empty."""
        ticks = self.tick_aggregator.get_ticks(symbol=symbol, limit=limit)
        if symbol and not ticks.get(symbol) and self.settings.upstox_access_token:
            try:
                quotes = self.feed_router.upstox.fetch_market_quote([symbol])
                for q in quotes.values():
                    lp = float(
                        q.get("last_price")
                        or (q.get("live_ohlc") or {}).get("close")
                        or (q.get("prev_ohlc") or {}).get("close")
                        or 0.0
                    )
                    vol = float((q.get("live_ohlc") or {}).get("volume") or 0.0)
                    if lp > 0:
                        self.tick_aggregator.ingest_feeds(
                            {symbol: {"ltpc": {"ltp": lp, "ltq": 0}, "vtt": vol}}
                        )
                        ticks = self.tick_aggregator.get_ticks(symbol=symbol, limit=limit)
                        break
            except Exception:
                pass
        return {"symbol": symbol, "ticks": ticks}

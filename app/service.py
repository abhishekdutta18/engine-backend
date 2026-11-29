"""Core orchestration service connecting storage, feeds, models, optimizer, and backtester.

Capabilities live in `app/engine/*` mixins; this module keeps construction, data ingestion
and shared helpers so `from app.service import EngineService` stays the single entry point.
"""

from __future__ import annotations

import threading
from typing import Any

import pandas as pd

from app.config import Settings, load_settings
from app.data.market_feed import MarketFeedRouter, sanitize_ohlcv
from app.data.upstox_feed import UpstoxTickAggregator
from app.engine.autopilot import AutopilotMixin
from app.engine.base import EngineState
from app.engine.execution import ExecutionMixin
from app.engine.forecasting import ForecastingMixin
from app.engine.journal import JournalMixin
from app.engine.llm_signals import LLMSignalsMixin
from app.engine.training import TrainingMixin
from app.models.auto_corrector import AutoCorrector
from app.models.llm_worker import GroqRegimeSidecar, compute_decayed_llm_signal
from app.models.options import analyze_option_chain
from app.models.timesfm_forecaster import TimesFMForecaster
from app.schemas import FeedBatchRequest, StockPredictRequest
from app.storage import StorageManager


class EngineService(
    TrainingMixin,
    ForecastingMixin,
    LLMSignalsMixin,
    JournalMixin,
    ExecutionMixin,
    AutopilotMixin,
    EngineState,
):
    """Coordinates data ingestion, drift-gated retraining, prediction, and optimization."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.storage = StorageManager(self.settings.db_path)
        self.feed_router = MarketFeedRouter(upstox_token=self.settings.upstox_access_token)
        self.tick_aggregator = UpstoxTickAggregator()
        self._last_tick_reconcile_ts = 0.0
        self._flush_lock = threading.Lock()
        self.auto_corrector = AutoCorrector()
        self.llm_sidecar = GroqRegimeSidecar(
            api_key=self.settings.groq_api_key,
            fast_model=self.settings.groq_fast_model,
            reasoning_model=self.settings.groq_reasoning_model,
            timeout_sec=self.settings.groq_timeout_sec,
            default_ttl_hours=self.settings.groq_ttl_hours,
        )
        self.timesfm = TimesFMForecaster(
            enabled=self.settings.enable_timesfm,
            model_id=self.settings.timesfm_model_id,
            max_context=self.settings.timesfm_max_context,
            max_horizon=self.settings.timesfm_max_horizon,
            cpu_threads=self.settings.cpu_threads,
            adapter_dir=self.settings.db_path.parent / "timesfm_lora_adapter",
        )

    @staticmethod
    def _storage_symbol(symbol: str, timeframe: str = "1d") -> str:
        """Namespace non-daily timeframes in SQLite while keeping 1d backward-compatible."""
        return symbol if timeframe == "1d" else f"{symbol}@{timeframe}"

    def _llm_context(self, symbol: str) -> tuple[float, bool, dict[str, Any] | None]:
        """Return (decayed_signal, veto, metadata) for the active Groq signal; neutral when disabled."""
        if not self.settings.enable_groq_sidecar:
            return 0.0, False, None
        return compute_decayed_llm_signal(self.storage.load_active_llm_signal(symbol))

    def _round_trip_cost_bps(self) -> float:
        return float(self.settings.transaction_cost_bps + self.settings.slippage_bps)

    def _to_inr(self, amount: float, currency: str) -> float:
        """Convert a price-currency amount into INR using the configured USD_INR_RATE."""
        return float(amount) * (self.settings.usd_inr_rate if currency == "USD" else 1.0)

    def ingest_feed(self, req: FeedBatchRequest) -> dict[str, Any]:
        """Ingest manual OHLCV bars or fetch directly from Upstox/yfinance into the buffer."""
        ingested: dict[str, int] = {}
        sources: dict[str, str] = {}

        if req.bars:
            by_sym: dict[str, list[dict[str, Any]]] = {}
            for bar in req.bars:
                by_sym.setdefault(bar.symbol, []).append(bar.model_dump())
            for sym, rows in by_sym.items():
                src = str(rows[-1].get("source", "manual"))
                df = sanitize_ohlcv(pd.DataFrame(rows))
                store_sym = self._storage_symbol(sym, req.timeframe)
                ingested[sym] = self.storage.upsert_bars(store_sym, df, source=src)
                sources[sym] = src

        if req.fetch_symbol:
            df, src = self.feed_router.fetch_bars(
                req.fetch_symbol, lookback_days=req.lookback_days, timeframe=req.timeframe
            )
            store_sym = self._storage_symbol(req.fetch_symbol, req.timeframe)
            ingested[req.fetch_symbol] = self.storage.upsert_bars(store_sym, df, source=src)
            sources[req.fetch_symbol] = src

        auto_trained: dict[str, Any] = {}
        for sym in ingested:
            store_sym = self._storage_symbol(sym, req.timeframe)
            self.reconcile_adaptive_alpha(sym, horizon=self.settings.default_horizon_days, timeframe=req.timeframe)
            pending = self.storage.pending_buffer_count(store_sym)
            if pending >= self.settings.buffer_train_threshold:
                try:
                    auto_trained[sym] = self.train_symbol(
                        sym, horizon=self.settings.default_horizon_days, timeframe=req.timeframe
                    )
                except ValueError:
                    pass

        return {
            "ingested": ingested,
            "sources": sources,
            "timeframe": req.timeframe,
            "auto_trained": auto_trained,
        }

    def _ensure_bars(self, symbol: str, min_rows: int = 80, timeframe: str = "1d") -> pd.DataFrame:
        store_sym = self._storage_symbol(symbol, timeframe)
        df = self.storage.load_bars(store_sym)
        if len(df) < min_rows:
            fetched, src = self.feed_router.fetch_bars(symbol, lookback_days=365, timeframe=timeframe)
            if not fetched.empty:
                self.storage.upsert_bars(store_sym, fetched, source=src)
                df = self.storage.load_bars(store_sym)
        return df

    def build_chart_spec(
        self, symbol: str, timeframe: str = "1d", horizon: int = 5, kind: str = "candlestick"
    ) -> dict[str, Any]:
        """Build a BlogsPro chart-engine compatible specification (max 60 categories)."""
        df = self._ensure_bars(symbol, min_rows=10, timeframe=timeframe)
        if df.empty:
            raise ValueError(f"No OHLCV bars available for {symbol} ({timeframe})")

        tail = df.tail(55)
        if kind == "forecast":
            pred = self.predict_stock(
                StockPredictRequest(symbol=symbol, horizon=horizon, timeframe=timeframe, include_attributions=False)
            )
            hist_slice = tail.tail(max(10, 55 - horizon))
            rows: list[list[Any]] = [["Date", "Close / Mean", "Upper 95%", "Lower 95%"]]
            for _, r in hist_slice.iterrows():
                c = round(float(r["close"]), 2)
                rows.append([str(r["ts"]), c, None, None])
            for pt in pred.get("forecast_path") or []:
                rows.append([pt["label"], round(pt["mean"], 2), round(pt["upper_95"], 2), round(pt["lower_95"], 2)])
            return {
                "type": "line",
                "title": f"{symbol} ({timeframe}) · Forecast Cone",
                "subtitle": f"Horizon +{horizon} ({timeframe}) · 95% Confidence Band",
                "source": "BlogsPro Quant Engine (BayesianRidge + GARCH + TimesFM)",
                "dashed": ["Upper 95%", "Lower 95%"],
                "data": rows,
            }

        rows = [["Date", "Open", "High", "Low", "Close"]]
        for _, r in tail.iterrows():
            rows.append(
                [
                    str(r["ts"]),
                    round(float(r["open"]), 2),
                    round(float(r["high"]), 2),
                    round(float(r["low"]), 2),
                    round(float(r["close"]), 2),
                ]
            )
        return {
            "type": "candlestick",
            "title": f"{symbol} ({timeframe}) · OHLC",
            "subtitle": f"Last {len(tail)} bars",
            "source": "Upstox V3 / yfinance via BlogsPro Quant Engine",
            "data": rows,
        }

    def get_option_chain(self, underlying: str, expiry: str | None = None, window_strikes: int = 10) -> dict[str, Any]:
        """Fetch and analyze live Upstox option chain (PCR, Max Pain, ATM Straddle, Greeks)."""
        expiries = self.feed_router.upstox.fetch_option_expiries(underlying)
        if not expiries:
            raise ValueError(f"No option contracts found for {underlying}")
        if expiry is not None and expiry not in expiries:
            raise ValueError(f"Expiry {expiry} not available for {underlying}; available: {expiries[:5]}")
        target_expiry = expiry if expiry else expiries[0]
        raw_chain = self.feed_router.upstox.fetch_option_chain(underlying, target_expiry)
        analytics = analyze_option_chain(raw_chain, window_strikes=window_strikes)
        analytics["underlying"] = underlying
        analytics["available_expiries"] = expiries[:10]
        return analytics

    def _default_watchlist(self) -> list[str]:
        if self.settings.upstox_ws_instruments:
            return list(self.settings.upstox_ws_instruments)
        return [
            "NSE_INDEX|Nifty 50",
            "NSE_EQ|INE002A01018",
            "NSE_EQ|INE040A01034",
            "NSE_EQ|INE467B01029",
            "NSE_EQ|INE009A01021",
            "NSE_EQ|INE090A01021",
            "NSE_EQ|INE062A01020",
        ]

    def _fetch_fno_context(self, symbol: str) -> dict[str, Any] | None:
        """Best-effort live F&O option chain summary for decision confirmation."""
        if not self.settings.upstox_access_token:
            return None
        try:
            chain = self.get_option_chain(symbol, window_strikes=5)
            return {
                "pcr_oi": chain.get("pcr_oi"),
                "max_pain": chain.get("max_pain"),
                "atm_implied_move_pct": chain.get("atm_implied_move_pct"),
            }
        except Exception:
            return None

    def sync_watchlist(
        self,
        symbols: list[str] | None = None,
        horizon: int = 1,
        timeframe: str = "1d",
        lookback_days: int = 30,
    ) -> dict[str, Any]:
        """Fetch latest bars, reconcile Adaptive Alpha, and drift-retrain watchlist symbols."""
        targets = symbols or self._default_watchlist()
        synced: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for sym in targets:
            try:
                df, src = self.feed_router.fetch_bars(sym, lookback_days=lookback_days, timeframe=timeframe)
                store_sym = self._storage_symbol(sym, timeframe)
                upserted = self.storage.upsert_bars(store_sym, df, source=src)
                aa = self.reconcile_adaptive_alpha(sym, horizon=horizon, timeframe=timeframe)
                pending = self.storage.pending_buffer_count(store_sym)
                trained_status = None
                if pending >= self.settings.buffer_train_threshold:
                    try:
                        res = self.train_symbol(sym, horizon=horizon, force=False, timeframe=timeframe)
                        trained_status = res.get("status")
                    except ValueError:
                        pass
                synced[sym] = {
                    "source": src,
                    "upserted": upserted,
                    "reconciled_now": aa.get("reconciled_now", 0),
                    "var_scale": aa.get("var_scale", 1.0),
                    "trained_status": trained_status,
                }
            except Exception as exc:
                errors[sym] = str(exc)
        return {"timeframe": timeframe, "horizon": horizon, "synced": synced, "errors": errors}

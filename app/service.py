"""Core orchestration service connecting storage, feeds, models, optimizer, and backtester."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from typing import Any

import numpy as np
import pandas as pd

from app.backtest.walk_forward import compute_accuracy_progression, run_walk_forward_backtest
from app.config import Settings, load_settings
from app.data.features import (
    build_stationary_features,
    detect_corporate_action_jumps,
)
from app.data.market_feed import MarketFeedRouter, sanitize_ohlcv
from app.data.crypto_feed import fetch_deribit_atm_option, fetch_deribit_instrument_price
from app.data.timeframes import bars_per_year, instrument_currency, is_crypto_symbol
from app.data.upstox_feed import UpstoxTickAggregator
from app.errors import TradingHaltedError
from app.execution_guards import available_delivery_quantity, open_order_ids
from app.paper_fills import evaluate_bar_exit, evaluate_tick_exit, realized_return_pct
from app.models.auto_corrector import AdaptiveState, AutoCorrector
from app.models.bayesian_model import BayesianReturnModel
from app.models.decision import combine_timeframe_decisions, evaluate_decision
from app.models.ensemble import combine_forecasts
from app.models.llm_worker import GroqRegimeSidecar, compute_decayed_llm_signal
from app.models.options import analyze_option_chain
from app.models.stationarity import check_stationarity, detect_drift
from app.models.timesfm_forecaster import TimesFMForecaster
from app.models.volatility import estimate_conditional_volatility
from app.portfolio.optimizer import optimize_portfolio
from app.schemas import (
    AlgoOrderRequest,
    AutopilotPortfolioRequest,
    AutopilotRunRequest,
    ConfluenceRequest,
    ExecuteDecisionRequest,
    FeedBatchRequest,
    LLMScoreRequest,
    OptimizeRequest,
    PaperTradeRequest,
    ScreenRequest,
    StockPredictRequest,
)
from app.storage import StorageManager

logger = logging.getLogger(__name__)

NON_ENTRY_ACTIONS = frozenset({"HOLD", "SELL", "REDUCE"})
TRADING_HALTED_FLAG = "trading_halted"
TICK_RECONCILE_INTERVAL_SEC = 5.0
BRACKET_WARNING = "Manual or GTT stop-loss required; entry order placed without broker SL leg"
NSE_OPTION_SL_FRACTION = 0.65
NSE_OPTION_TARGET_MULTIPLE = 1.60


def _assert_upstox_tradeable(symbol: str) -> None:
    """Upstox routes only NSE/BSE instruments; crypto spot and Deribit options are USD-quoted and unroutable."""
    if is_crypto_symbol(symbol):
        raise ValueError(
            f"{symbol} is a crypto instrument and cannot be ordered through Upstox; "
            "track it in the paper journal or the autopilot crypto sleeve instead"
        )


class EngineService:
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

    @property
    def runtime_trading_halted(self) -> bool:
        """Kill-switch state, stored in SQLite so the API, timers, and CLI scripts all honour it."""
        return self.storage.get_runtime_flag(TRADING_HALTED_FLAG, "0") == "1"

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

    def reconcile_adaptive_alpha(self, symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, Any]:
        """Reconcile pending predictions with newly arrived bars and update Adaptive Alpha state."""
        store_sym = self._storage_symbol(symbol, timeframe)
        df = self.storage.load_bars(store_sym)
        pending = self.storage.load_pending_predictions(store_sym, horizon)
        raw_state = self.storage.load_adaptive_state(store_sym, horizon)
        state = AdaptiveState(
            bias=raw_state["bias"],
            var_scale=raw_state["var_scale"],
            n_reconciled=raw_state["n_reconciled"],
            last_error=raw_state["last_error"],
        )
        new_state, reconciled_ids = self.auto_corrector.reconcile_and_update(state, pending, df, horizon)
        if reconciled_ids:
            self.storage.mark_predictions_reconciled(reconciled_ids)
            self.storage.save_adaptive_state(
                store_sym,
                horizon,
                new_state.bias,
                new_state.var_scale,
                new_state.n_reconciled,
                new_state.last_error,
            )
            if new_state.needs_retrain:
                try:
                    self.train_symbol(symbol, horizon=horizon, force=True, timeframe=timeframe)
                except ValueError as exc:
                    logger.warning("Shock-triggered retrain failed for %s (%s): %s", symbol, timeframe, exc)
        return {
            "symbol": symbol,
            "horizon": horizon,
            "timeframe": timeframe,
            "bias": new_state.bias,
            "var_scale": new_state.var_scale,
            "n_reconciled": new_state.n_reconciled,
            "last_error": new_state.last_error,
            "reconciled_now": len(reconciled_ids),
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

    def train_symbol(self, symbol: str, horizon: int = 1, force: bool = False, timeframe: str = "1d") -> dict[str, Any]:
        """Train (or drift-check and retrain) BayesianReturnModel for a symbol."""
        store_sym = self._storage_symbol(symbol, timeframe)
        df = self._ensure_bars(symbol, timeframe=timeframe)
        feat_df = build_stationary_features(df, horizon=horizon)
        train_df = feat_df.dropna(subset=["target_return"]).copy()
        if len(train_df) < 30:
            raise ValueError(f"Insufficient training observations for {symbol} ({len(train_df)} < 30)")

        returns = train_df["ret_1d"].to_numpy(dtype=float)
        mid = len(returns) // 2
        drift_info = detect_drift(
            returns[:mid],
            returns[mid:],
            psi_threshold=self.settings.drift_psi_threshold,
            ks_alpha=self.settings.drift_ks_alpha,
        )

        existing = self.storage.load_latest_model(store_sym, horizon)
        if existing is not None and not force and not drift_info["drift_detected"]:
            pending = self.storage.pending_buffer_count(store_sym)
            if pending < self.settings.buffer_train_threshold:
                _, metrics = existing
                self.storage.log_drift(store_sym, drift_info["psi"], drift_info["ks_pvalue"], False)
                return {"status": "skipped_no_drift", "drift": drift_info, "metrics": metrics}

        # Chronological 80/20 split with `horizon` purged boundary rows to prevent multi-step leakage
        split_idx = max(30 + horizon, int(len(train_df) * 0.8))
        fit_end = max(30, split_idx - horizon)
        fit_slice = train_df.iloc[:fit_end]
        val_slice = train_df.iloc[split_idx:]

        challenger = BayesianReturnModel()
        metrics = challenger.fit(fit_slice)
        metrics["drift"] = drift_info

        activate = True
        status = "trained"
        if len(val_slice) >= 5:
            val_preds = np.array([challenger.predict_row(r).mean for _, r in val_slice.iterrows()])
            val_acts = val_slice["target_return"].to_numpy(dtype=float)
            metrics["val_rmse"] = float(np.sqrt(np.mean((val_preds - val_acts) ** 2)))

        if existing is not None and not force and not drift_info["drift_detected"]:
            activate, status = self._champion_challenger_gate(
                challenger, existing, train_df, val_slice, horizon, metrics
            )

        if activate:
            # Refit on full train_df after passing challenger gate
            challenger.fit(train_df)
            metrics["train_end_ts"] = str(train_df["ts"].iloc[-1])
        else:
            metrics["train_end_ts"] = str(fit_slice["ts"].iloc[-1])

        self.storage.save_model(store_sym, horizon, challenger, metrics, activate=activate)
        self.storage.mark_buffer_processed(store_sym)
        self.storage.log_drift(store_sym, drift_info["psi"], drift_info["ks_pvalue"], activate)
        return {"status": status, "timeframe": timeframe, "drift": drift_info, "metrics": metrics}

    @staticmethod
    def _champion_challenger_gate(
        challenger: BayesianReturnModel,
        existing: tuple[Any, dict[str, Any]],
        train_df: pd.DataFrame,
        val_slice: pd.DataFrame,
        horizon: int,
        metrics: dict[str, Any],
    ) -> tuple[bool, str]:
        """Compare challenger vs champion strictly on rows neither model was trained on.

        Eligible rows are in the challenger's purged holdout AND at least `horizon` bars after the
        champion's `train_end_ts`, so neither the champion's features nor its overlapping forward
        targets leak into the comparison. Legacy champions without a stored cutoff cannot be judged
        out-of-sample, so the challenger is promoted.
        """
        champ_model, champ_metrics = existing
        cutoff = champ_metrics.get("train_end_ts")
        if not cutoff:
            return True, "trained_legacy_champion_replaced"

        ts = train_df["ts"].astype(str).reset_index(drop=True)
        after_cutoff = ts[ts > str(cutoff)]
        if len(after_cutoff) <= horizon:
            return False, "rejected_insufficient_oos"
        first_clean_ts = after_cutoff.iloc[horizon]
        oos = val_slice[val_slice["ts"].astype(str) >= first_clean_ts]
        metrics["champion_oos_rows"] = int(len(oos))
        if len(oos) < 5:
            return False, "rejected_insufficient_oos"

        acts = oos["target_return"].to_numpy(dtype=float)
        chal_preds = np.array([challenger.predict_row(r).mean for _, r in oos.iterrows()])
        champ_preds = np.array([champ_model.predict_row(r).mean for _, r in oos.iterrows()])
        chal_rmse = float(np.sqrt(np.mean((chal_preds - acts) ** 2)))
        champ_rmse = float(np.sqrt(np.mean((champ_preds - acts) ** 2)))
        metrics["challenger_oos_rmse"] = chal_rmse
        metrics["champion_oos_rmse"] = champ_rmse
        if chal_rmse > champ_rmse * 1.02:
            return False, "rejected_challenger"
        return True, "trained"

    def rollback(self, symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, Any]:
        """Roll back to the previous model artifact for (symbol, horizon, timeframe)."""
        return self.storage.rollback_model(self._storage_symbol(symbol, timeframe), horizon)

    def predict_stock(self, req: StockPredictRequest) -> dict[str, Any]:
        """Predict mean, variance, tail risk, multi-step time-band path, and attributions."""
        store_sym = self._storage_symbol(req.symbol, req.timeframe)
        df = self._ensure_bars(req.symbol, timeframe=req.timeframe)
        feat_df = build_stationary_features(df, horizon=req.horizon)
        if feat_df.empty:
            raise ValueError(f"Insufficient OHLCV history for {req.symbol} ({req.timeframe})")

        latest_ts = str(feat_df.iloc[-1]["ts"])
        # Cache key includes the last close so an in-place bar revision never serves a stale forecast
        cache_key = f"{latest_ts}|{float(df['close'].iloc[-1]):.6f}"
        use_tfm = self.settings.enable_timesfm and (True if req.use_timesfm is None else req.use_timesfm)
        llm_sig, llm_veto, llm_meta = self._llm_context(req.symbol)
        cache_allowed = req.include_attributions and llm_meta is None
        if cache_allowed:
            cached = self.storage.get_forecast_cache(store_sym, req.horizon, cache_key)
            if cached is not None and "decision" in cached:
                cached_has_tfm = "timesfm" in (cached.get("components") or {})
                if cached_has_tfm == use_tfm:
                    return cached

        loaded = self.storage.load_latest_model(store_sym, req.horizon)
        if loaded is None:
            self.train_symbol(req.symbol, horizon=req.horizon, force=True, timeframe=req.timeframe)
            loaded = self.storage.load_latest_model(store_sym, req.horizon)
        assert loaded is not None
        model, _ = loaded

        latest_row = feat_df.iloc[-1]
        bayes_pred = model.predict_row(latest_row)

        returns = feat_df["ret_1d"].to_numpy(dtype=float)
        tfm_res = self.timesfm.forecast_returns(returns, horizon=req.horizon) if use_tfm else None

        vol_est = estimate_conditional_volatility(returns, expected_mean=bayes_pred.mean, horizon=req.horizon)
        ensemble = combine_forecasts(bayes_pred, vol_est, tfm_res)

        # Reconcile any newly realized predictions and apply Adaptive Alpha auto-correction
        aa_info = self.reconcile_adaptive_alpha(req.symbol, horizon=req.horizon, timeframe=req.timeframe)
        aa_state = AdaptiveState(
            bias=aa_info["bias"],
            var_scale=aa_info["var_scale"],
            n_reconciled=aa_info["n_reconciled"],
            last_error=aa_info["last_error"],
        )
        self.storage.log_prediction(store_sym, req.horizon, latest_ts, ensemble.mean, ensemble.variance)
        adj_mean, adj_var = self.auto_corrector.apply(ensemble.mean, ensemble.variance, aa_state)
        ensemble.components["adaptive_alpha"] = aa_info

        vol_tail = estimate_conditional_volatility(returns, expected_mean=adj_mean, horizon=req.horizon)
        stat_info = check_stationarity(returns)
        corp_jumps = detect_corporate_action_jumps(df)
        if corp_jumps:
            stat_info["corporate_action_jumps"] = corp_jumps[-5:]

        last_close = float(df["close"].iloc[-1])
        std_h = float(np.sqrt(adj_var))
        hist_tail = [
            {"ts": str(r["ts"]), "close": float(r["close"])}
            for _, r in df.tail(60).iterrows()
        ]
        forecast_band = {
            "last_close": last_close,
            "projected_mean": float(last_close * np.exp(adj_mean)),
            "upper_95": float(last_close * np.exp(adj_mean + 1.96 * std_h)),
            "lower_95": float(last_close * np.exp(adj_mean - 1.96 * std_h)),
        }

        # Multi-step time-band trajectory (step k=1..horizon with sqrt(k) uncertainty scaling)
        h_steps = max(req.horizon, 1)
        forecast_path = []
        for k in range(1, h_steps + 1):
            frac = k / h_steps
            mu_k = adj_mean * frac
            std_k = std_h * np.sqrt(frac)
            forecast_path.append(
                {
                    "step": k,
                    "label": f"+{k} ({req.timeframe})",
                    "mean": float(last_close * np.exp(mu_k)),
                    "upper_95": float(last_close * np.exp(mu_k + 1.96 * std_k)),
                    "lower_95": float(last_close * np.exp(mu_k - 1.96 * std_k)),
                }
            )

        decision = evaluate_decision(
            mean=adj_mean,
            variance=adj_var,
            last_close=last_close,
            var_95=vol_tail.var_95,
            cvar_95=vol_tail.cvar_95,
            is_stationary=bool(stat_info.get("is_stationary", True)),
            var_scale=float(aa_info.get("var_scale", 1.0)),
            cost_bps=self._round_trip_cost_bps(),
            max_weight=self.settings.max_position_weight,
            llm_signal=llm_sig,
            llm_veto=llm_veto,
        )
        if llm_meta is not None:
            decision["llm_context"] = llm_meta

        result = {
            "mean": adj_mean,
            "variance": adj_var,
            "symbol": req.symbol,
            "horizon": req.horizon,
            "timeframe": req.timeframe,
            "std_dev": std_h,
            "var_95": vol_tail.var_95,
            "cvar_95": vol_tail.cvar_95,
            "components": ensemble.components,
            "attributions": bayes_pred.attributions if req.include_attributions else None,
            "stationarity": stat_info,
            "history_series": hist_tail,
            "forecast_band": forecast_band,
            "forecast_path": forecast_path,
            "decision": decision,
        }
        if cache_allowed:
            self.storage.set_forecast_cache(store_sym, req.horizon, cache_key, result)
        return result

    def optimize(self, req: OptimizeRequest) -> dict[str, Any]:
        """Compute expected returns, forward variances, and unified GARCH+Bayes+LW portfolio weights."""
        mus: list[float] = []
        fwd_vars: list[float] = []
        asset_forecasts: list[dict[str, Any]] = []
        ret_series: dict[str, pd.Series] = {}

        for sym in req.symbols:
            pred = self.predict_stock(
                StockPredictRequest(
                    symbol=sym,
                    horizon=req.horizon,
                    timeframe=req.timeframe,
                    include_attributions=False,
                    use_timesfm=req.use_timesfm,
                )
            )
            mus.append(pred["mean"])
            fwd_vars.append(pred["variance"])
            comps = pred.get("components") or {}
            asset_forecasts.append(
                {
                    "symbol": sym,
                    "mean": pred["mean"],
                    "std_dev": pred["std_dev"],
                    "var_95": pred["var_95"],
                    "vol_method": comps.get("volatility", {}).get("method", "ewma"),
                    "has_timesfm": "timesfm" in comps,
                }
            )
            bars = self.storage.load_bars(self._storage_symbol(sym, req.timeframe), limit=req.lookback_days)
            s = np.log(bars["close"].astype(float)).diff().dropna()
            s.index = bars["ts"].iloc[1:].astype(str)
            ret_series[sym] = s

        returns_df = pd.DataFrame(ret_series)
        res = optimize_portfolio(
            symbols=req.symbols,
            expected_returns=np.asarray(mus, dtype=float),
            returns_df=returns_df,
            risk_aversion=req.risk_aversion,
            max_weight=req.max_weight,
            prev_weights=req.prev_weights,
            turnover_penalty=req.turnover_penalty,
            horizon=req.horizon,
            forward_variances=np.asarray(fwd_vars, dtype=float),
            periods_per_year=bars_per_year(req.timeframe, is_crypto=all(is_crypto_symbol(s) for s in req.symbols)),
        )
        res["asset_forecasts"] = asset_forecasts
        return res

    def backtest(
        self, symbol: str, horizon: int, train_window: int, step_size: int, cost_bps: float, timeframe: str = "1d"
    ) -> dict[str, Any]:
        """Run walk-forward backtest for a symbol."""
        df = self._ensure_bars(symbol, min_rows=train_window + horizon + 35, timeframe=timeframe)
        result = run_walk_forward_backtest(
            df_ohlcv=df,
            horizon=horizon,
            train_window=train_window,
            step_size=step_size,
            cost_bps=cost_bps,
            timeframe=timeframe,
            is_crypto=is_crypto_symbol(symbol),
        )
        return {**result, "symbol": symbol, "timeframe": timeframe}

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

    def get_performance_dashboard(self, symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, Any]:
        """Compute visual accuracy/RMSE progression + BlogsPro chart specs on real market data."""
        df = self._ensure_bars(symbol, min_rows=120, timeframe=timeframe)
        prog = compute_accuracy_progression(df, horizon=horizon, cost_bps=self._round_trip_cost_bps())
        candle_spec = self.build_chart_spec(symbol=symbol, timeframe=timeframe, horizon=horizon, kind="candlestick")
        aa = self.reconcile_adaptive_alpha(symbol=symbol, horizon=horizon, timeframe=timeframe)

        acc_rows = [["Date", "Rolling %", "Cumulative %", "50% Base"]]
        ret_rows = [["Date", "Engine %", "Buy & Hold"]]
        rmse_rows = [["Date", "RMSE (bps)"]]
        for pt in prog["progression"]:
            acc_rows.append([pt["ts"], pt["rolling_accuracy_pct"], pt["cumulative_accuracy_pct"], 50.0])
            ret_rows.append([pt["ts"], pt["strategy_return_pct"], pt["benchmark_return_pct"]])
            rmse_rows.append([pt["ts"], pt["rolling_rmse_bps"]])

        return {
            **prog,
            "symbol": symbol,
            "timeframe": timeframe,
            "horizon": horizon,
            "adaptive_alpha": aa,
            "charts": {
                "candlestick": candle_spec,
                "accuracy": {
                    "type": "line",
                    "title": f"{symbol} · Accuracy Improvement",
                    "subtitle": "Expanding directional accuracy (%) vs 50% baseline",
                    "source": "Real market data walk-forward evaluation",
                    "dashed": ["50% Base"],
                    "data": acc_rows,
                },
                "returns": {
                    "type": "line",
                    "title": f"{symbol} · Return vs Benchmark (%)",
                    "subtitle": "Out-of-sample expanding model vs Buy & Hold",
                    "source": "Real market data walk-forward evaluation",
                    "dashed": ["Buy & Hold"],
                    "data": ret_rows,
                },
                "rmse": {
                    "type": "line",
                    "title": f"{symbol} · Prediction Error (RMSE)",
                    "subtitle": "Rolling RMSE (bps) as training sample grows",
                    "source": "Real market data walk-forward evaluation",
                    "data": rmse_rows,
                },
            },
        }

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

    def make_decision(
        self,
        symbol: str,
        horizon: int = 5,
        timeframe: str = "1d",
        cost_bps: float = 15.0,
        max_weight: float = 0.35,
        max_cvar_95: float = 0.12,
        include_fno: bool = True,
    ) -> dict[str, Any]:
        """Run full ensemble prediction and return risk-gated trade decision with optional F&O confirmation."""
        pred = self.predict_stock(
            StockPredictRequest(symbol=symbol, horizon=horizon, timeframe=timeframe, use_timesfm=True)
        )
        last_close = float((pred.get("forecast_band") or {}).get("last_close") or 0.0)
        aa = (pred.get("components") or {}).get("adaptive_alpha") or {}
        fno_ctx = self._fetch_fno_context(symbol) if include_fno else None
        llm_sig, llm_veto, llm_meta = self._llm_context(symbol)
        dec = evaluate_decision(
            mean=pred["mean"],
            variance=pred["variance"],
            last_close=last_close,
            var_95=pred["var_95"],
            cvar_95=pred["cvar_95"],
            is_stationary=bool((pred.get("stationarity") or {}).get("is_stationary", True)),
            var_scale=float(aa.get("var_scale", 1.0)),
            cost_bps=cost_bps,
            max_weight=max_weight,
            max_cvar_95=max_cvar_95,
            pcr_oi=fno_ctx.get("pcr_oi") if fno_ctx else None,
            max_pain=fno_ctx.get("max_pain") if fno_ctx else None,
            atm_implied_move_pct=fno_ctx.get("atm_implied_move_pct") if fno_ctx else None,
            llm_signal=llm_sig,
            llm_veto=llm_veto,
        )
        out = {"symbol": symbol, "horizon": horizon, "timeframe": timeframe, **dec}
        if llm_meta is not None:
            out["llm_context"] = llm_meta
        return out

    async def score_llm_text(self, req: LLMScoreRequest) -> dict[str, Any]:
        """Asynchronously score unstructured news/filing via Groq sidecar and persist to SQLite."""
        scored = await self.llm_sidecar.score_text(
            symbol=req.symbol,
            text=req.text,
            published_at=req.published_at,
            deep_reasoning=req.deep_reasoning,
            ttl_hours=req.ttl_hours,
        )
        is_fallback = bool(scored.pop("is_fallback", False))
        if is_fallback:
            # Neutral fail-open results are returned to the caller but never stored, so an outage
            # cannot masquerade as a fresh "benign" signal in the journal or the UI history.
            return {**scored, "persisted": False}
        return {**self.storage.save_llm_signal(**scored), "persisted": True}

    def get_llm_signals(self, symbol: str | None = None, limit: int = 50) -> dict[str, Any]:
        """Return active decayed signal for a symbol (if given) and recent Groq sidecar records."""
        active = None
        if symbol:
            _, _, active = compute_decayed_llm_signal(self.storage.load_active_llm_signal(symbol))
        return {"active": active, "signals": self.storage.list_llm_signals(limit=limit)}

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

    def screen_universe(self, req: ScreenRequest) -> dict[str, Any]:
        """Rank watchlist or custom symbols by SNR, actionable decision, and risk/reward."""
        targets = req.symbols or self._default_watchlist()
        rows: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        action_rank = {"STRONG BUY": 4, "BUY": 3, "SELL": 2, "REDUCE": 1, "HOLD": 0}

        for sym in targets:
            try:
                pred = self.predict_stock(
                    StockPredictRequest(
                        symbol=sym,
                        horizon=req.horizon,
                        timeframe=req.timeframe,
                        include_attributions=False,
                        use_timesfm=True,
                    )
                )
                last_close = float((pred.get("forecast_band") or {}).get("last_close") or 0.0)
                aa = (pred.get("components") or {}).get("adaptive_alpha") or {}
                fno_ctx = self._fetch_fno_context(sym) if req.include_fno else None
                llm_sig, llm_veto, _ = self._llm_context(sym)
                dec = evaluate_decision(
                    mean=pred["mean"],
                    variance=pred["variance"],
                    last_close=last_close,
                    var_95=pred["var_95"],
                    cvar_95=pred["cvar_95"],
                    is_stationary=bool((pred.get("stationarity") or {}).get("is_stationary", True)),
                    var_scale=float(aa.get("var_scale", 1.0)),
                    cost_bps=self._round_trip_cost_bps(),
                    max_weight=self.settings.max_position_weight,
                    pcr_oi=fno_ctx.get("pcr_oi") if fno_ctx else None,
                    max_pain=fno_ctx.get("max_pain") if fno_ctx else None,
                    atm_implied_move_pct=fno_ctx.get("atm_implied_move_pct") if fno_ctx else None,
                    llm_signal=llm_sig,
                    llm_veto=llm_veto,
                )
                rows.append(
                    {
                        "symbol": sym,
                        "action": dec["action"],
                        "llm_veto": llm_veto,
                        "confidence_pct": dec["confidence_pct"],
                        "z_score": dec["z_score"],
                        "expected_return_pct": round(float(pred["mean"]) * 100.0, 2),
                        "position_size_pct": dec["position_size_pct"],
                        "entry_price": dec["entry_price"],
                        "stop_loss": dec["stop_loss"],
                        "target_price": dec["target_price"],
                        "risk_reward": dec["risk_reward"],
                        "cvar_95_pct": round(float(pred["cvar_95"]) * 100.0, 2),
                    }
                )
            except Exception as exc:
                errors[sym] = str(exc)

        rows.sort(
            key=lambda r: (action_rank.get(r["action"], 0), abs(r["z_score"]), r["confidence_pct"]),
            reverse=True,
        )
        return {
            "horizon": req.horizon,
            "timeframe": req.timeframe,
            "scanned": len(targets),
            "results": rows[: req.top_n],
            "errors": errors,
        }

    def confluence_decision(self, req: ConfluenceRequest) -> dict[str, Any]:
        """Evaluate decisions across multiple timeframes and compute a weighted consensus."""
        per_tf: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}
        for tf in req.timeframes:
            try:
                per_tf[tf] = self.make_decision(
                    symbol=req.symbol,
                    horizon=req.horizon,
                    timeframe=tf,
                    cost_bps=req.cost_bps,
                    include_fno=(req.include_fno and tf == req.timeframes[-1]),
                )
            except Exception as exc:
                errors[tf] = str(exc)
        if not per_tf:
            raise ValueError(f"Unable to compute confluence for {req.symbol}: {errors}")
        consensus = combine_timeframe_decisions(per_tf)
        return {"symbol": req.symbol, "horizon": req.horizon, **consensus, "errors": errors}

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

    def get_algo_account(self) -> dict[str, Any]:
        """Return Upstox funds/margin, positions, holdings, order book, and kill-switch state."""
        upstox = self.feed_router.upstox
        errors: dict[str, str] = {}

        def _safe(key: str, fn: Any, default: Any) -> Any:
            try:
                return fn()
            except Exception as exc:
                errors[key] = str(exc)
                return default

        res = {
            "algo_live_trading": self.settings.algo_live_trading,
            "trading_halted": self.runtime_trading_halted,
            "max_order_value_inr": self.settings.algo_max_order_value_inr,
            "upstox_configured": self.settings.upstox_access_token is not None,
            "funds": _safe("funds", upstox.fetch_funds_and_margin, {}),
            "positions": _safe("positions", upstox.fetch_positions, []),
            "holdings": _safe("holdings", upstox.fetch_holdings, []),
            "orders": _safe("orders", upstox.fetch_order_book, []),
            "errors": errors,
        }
        if errors and any("401" in v for v in errors.values()):
            res["auth_note"] = (
                "Current Upstox token is a Market-Data/Analytics token (valid for quotes, option chains, and WebSocket ticks). "
                "Upstox portfolio/margin & live order endpoints require a daily interactive OAuth trading token."
            )
        return res

    def _estimate_order_value(
        self, instrument_token: str, quantity: int, order_type: str, price: float, trigger_price: float
    ) -> float:
        """Fail-closed order value estimator using limit/trigger price or live/stored reference close."""
        if order_type in ("LIMIT", "SL") and price > 0:
            return float(price * quantity)

        ref_price = 0.0
        if self.settings.upstox_access_token:
            try:
                quotes = self.feed_router.upstox.fetch_market_quote([instrument_token])
                for q in quotes.values():
                    lp = float(
                        q.get("last_price")
                        or (q.get("live_ohlc") or {}).get("close")
                        or (q.get("prev_ohlc") or {}).get("close")
                        or (q.get("ohlc") or {}).get("close")
                        or 0.0
                    )
                    if lp > 0:
                        ref_price = lp
                        break
            except Exception:
                ref_price = 0.0
        if ref_price <= 0:
            df = self.storage.load_bars(instrument_token, limit=1)
            if not df.empty:
                ref_price = float(df["close"].iloc[-1])

        if ref_price <= 0 and order_type == "SL-M" and trigger_price > 0:
            ref_price = float(trigger_price)
        if ref_price <= 0:
            raise ValueError(f"Cannot verify order value: no reference price available for {instrument_token}")
        return float(ref_price * quantity)

    def place_algo_order(
        self,
        req: AlgoOrderRequest,
        planned_stop_loss: float | None = None,
        planned_target: float | None = None,
    ) -> dict[str, Any]:
        """Validate, risk-cap, and dry-run or execute an Upstox V3 order."""
        token = req.instrument_token.strip()
        if not token:
            raise ValueError("instrument_token must not be empty")
        _assert_upstox_tradeable(token)
        if req.disclosed_quantity > req.quantity:
            raise ValueError("disclosed_quantity cannot exceed quantity")
        if req.order_type in ("MARKET", "SL-M") and req.price > 0:
            raise ValueError(f"price must be 0 for {req.order_type} orders")
        if req.order_type in ("LIMIT", "SL") and req.price <= 0:
            raise ValueError(f"price > 0 is required for {req.order_type} orders")
        if req.order_type in ("SL", "SL-M") and req.trigger_price <= 0:
            raise ValueError(f"trigger_price > 0 is required for {req.order_type} orders")

        est_value = self._estimate_order_value(
            token, req.quantity, req.order_type, req.price, req.trigger_price
        )
        if est_value > self.settings.algo_max_order_value_inr:
            raise ValueError(
                f"Estimated order value ₹{est_value:,.2f} exceeds ALGO_MAX_ORDER_VALUE_INR (₹{self.settings.algo_max_order_value_inr:,.2f})"
            )

        payload = {
            "quantity": int(req.quantity),
            "product": req.product,
            "validity": req.validity,
            "price": float(req.price),
            "tag": req.tag,
            "instrument_token": token,
            "order_type": req.order_type,
            "transaction_type": req.transaction_type,
            "disclosed_quantity": int(req.disclosed_quantity),
            "trigger_price": float(req.trigger_price),
            "is_amo": bool(req.is_amo),
            "slice": bool(req.slice_order),
        }

        if req.dry_run:
            return {
                "mode": "DRY_RUN",
                "executed": False,
                "algo_live_trading": self.settings.algo_live_trading,
                "trading_halted": self.runtime_trading_halted,
                "estimated_value_inr": round(est_value, 2),
                "payload": payload,
            }

        self._assert_trading_not_halted()
        if not self.settings.algo_live_trading or not req.confirm_live:
            raise ValueError("Live trading blocked: requires ALGO_LIVE_TRADING=true and confirm_live=true")

        # Claim the idempotency key BEFORE contacting the broker so a retried or double-clicked request
        # can never produce a second live order, even if the first broker call timed out ambiguously.
        idem_key = req.idempotency_key or f"auto-{uuid.uuid4().hex}"
        audit = self.storage.reserve_algo_order(idem_key, payload, planned_stop_loss, planned_target)
        try:
            broker_resp = self.feed_router.upstox.place_order_v3(payload)
        except Exception as exc:
            self.storage.finalize_algo_order(audit["id"], "FAILED", {"error": str(exc)})
            raise
        self.storage.finalize_algo_order(audit["id"], "SUBMITTED", broker_resp)
        return {
            "mode": "LIVE",
            "executed": True,
            "idempotency_key": idem_key,
            "audit_id": audit["id"],
            "estimated_value_inr": round(est_value, 2),
            "payload": payload,
            "broker_response": broker_resp,
        }

    def _assert_trading_not_halted(self) -> None:
        if self.runtime_trading_halted:
            raise TradingHaltedError("Trading halted by kill switch; POST /algo/kill-switch {\"halted\": false} to resume")

    def set_trading_halted(self, halted: bool, cancel_open: bool = False) -> dict[str, Any]:
        """Engage or release the kill switch; when engaging, optionally cancel all working broker orders."""
        self.storage.set_runtime_flag(TRADING_HALTED_FLAG, "1" if halted else "0")
        cancelled: list[str] = []
        errors: dict[str, str] = {}
        if halted and cancel_open:
            try:
                order_ids = open_order_ids(self.feed_router.upstox.fetch_order_book())
            except Exception as exc:
                order_ids = []
                errors["order_book"] = str(exc)
            for oid in order_ids:
                try:
                    self.feed_router.upstox.cancel_order_v3(oid)
                    cancelled.append(oid)
                except Exception as exc:
                    errors[oid] = str(exc)
        logger.warning("Kill switch set: trading_halted=%s cancel_open=%s cancelled=%s", halted, cancel_open, cancelled)
        return {"trading_halted": halted, "cancelled_order_ids": cancelled, "cancel_errors": errors}

    def cancel_algo_order(self, order_id: str, confirm_live: bool = False) -> dict[str, Any]:
        """Cancel an open Upstox V3 order when live trading kill-switch is enabled."""
        if not self.settings.algo_live_trading or not confirm_live:
            raise ValueError("Live order cancellation blocked: requires ALGO_LIVE_TRADING=true and confirm_live=true")
        return self.feed_router.upstox.cancel_order_v3(order_id)

    def execute_decision_order(self, req: ExecuteDecisionRequest) -> dict[str, Any]:
        """Convert a Decision Engine signal into an auto-sized Upstox V3 order (dry-run by default)."""
        _assert_upstox_tradeable(req.symbol.strip())
        dec = self.make_decision(
            symbol=req.symbol, horizon=req.horizon, timeframe=req.timeframe, include_fno=True
        )
        action = str(dec.get("action", "HOLD"))
        if action == "HOLD":
            if req.dry_run:
                return {
                    "decision": dec,
                    "order": {
                        "mode": "SKIPPED_HOLD",
                        "executed": False,
                        "reason": f"Decision for {req.symbol} is HOLD; no order generated",
                    },
                }
            raise ValueError(f"Decision for {req.symbol} is HOLD; no order generated")

        tx_type = "BUY" if action in ("STRONG BUY", "BUY") else "SELL"
        entry = float(dec.get("entry_price") or 0.0)
        if entry <= 0:
            raise ValueError(f"Invalid entry_price for {req.symbol}")

        size_pct = float(dec.get("position_size_pct") or 0.0)
        if tx_type == "SELL" and size_pct <= 0:
            # Derive risk-gated intraday/exit allocation from confidence when long-only Kelly is 0%
            size_pct = min(float(dec.get("confidence_pct") or 0) * 0.25, self.settings.max_position_weight * 100.0)
        if size_pct <= 0:
            raise ValueError(f"Position size is 0% for {req.symbol} ({action}); no order generated")

        alloc_inr = min(req.capital_inr * (size_pct / 100.0), self.settings.algo_max_order_value_inr)
        qty = int(alloc_inr // entry)
        if qty < 1:
            raise ValueError(
                f"Computed quantity < 1 share (alloc ₹{alloc_inr:,.2f} < entry ₹{entry:,.2f})"
            )

        warnings: list[str] = []
        if tx_type == "SELL" and req.product == "D":
            warnings.extend(self._check_delivery_sell(req.symbol, qty, strict=not req.dry_run))

        order_req = AlgoOrderRequest(
            instrument_token=req.symbol,
            transaction_type=tx_type,
            quantity=qty,
            order_type=req.order_type,
            product=req.product,
            price=entry if req.order_type == "LIMIT" else 0.0,
            dry_run=req.dry_run,
            confirm_live=req.confirm_live,
            idempotency_key=req.idempotency_key,
        )
        order_res = self.place_algo_order(
            order_req, planned_stop_loss=dec.get("stop_loss"), planned_target=dec.get("target_price")
        )
        return {
            "decision": dec,
            "order": order_res,
            "planned_stop_loss": dec.get("stop_loss"),
            "planned_target": dec.get("target_price"),
            "bracket_warning": BRACKET_WARNING,
            "warnings": warnings,
        }

    def _check_delivery_sell(self, instrument_token: str, qty: int, strict: bool) -> list[str]:
        """Block product-D sells larger than held shares (no naked delivery shorts).

        Live orders (`strict`) fail closed when holdings cannot be verified; dry-runs report a warning.
        """
        try:
            available = available_delivery_quantity(
                instrument_token,
                self.feed_router.upstox.fetch_holdings(),
                self.feed_router.upstox.fetch_positions(),
            )
        except Exception as exc:
            if strict:
                raise ValueError(f"Cannot verify holdings for delivery SELL of {instrument_token}: {exc}") from exc
            return [f"Holdings unverified ({exc}); a live delivery SELL would be blocked until they can be checked"]
        if qty > available:
            raise ValueError(
                f"Naked delivery short blocked: SELL {qty} {instrument_token} on product D exceeds held quantity {available}"
            )
        return []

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

    def _autopilot_symbols(self, market: str, symbols: list[str] | None) -> list[str]:
        if symbols:
            return symbols
        crypto = list(self.settings.crypto_ws_symbols) or ["BTC-USD", "ETH-USD", "SOL-USD"]
        if market == "crypto":
            return crypto
        nse = self._default_watchlist()
        if market == "all":
            return nse + [c for c in crypto if c not in nse]
        return nse

    def run_autopilot_cycle(self, req: AutopilotRunRequest) -> dict[str, Any]:
        """Reconcile open trades, scan NSE/Crypto watchlist, and open non-duplicate directional paper trades."""
        rec = self.reconcile_paper_trades()
        open_pairs = {(t["symbol"], t["timeframe"]) for t in self.storage.list_paper_trades(status="OPEN", limit=200)}
        target_syms = self._autopilot_symbols(req.market, req.symbols)
        scan = self.screen_universe(
            ScreenRequest(symbols=target_syms, horizon=req.horizon, timeframe=req.timeframe, top_n=20)
        )
        opened: list[dict[str, Any]] = []
        for row in scan.get("results", []):
            act = str(row.get("action", "HOLD"))
            if act == "HOLD" or (row["symbol"], req.timeframe) in open_pairs:
                continue
            size_pct = float(row.get("position_size_pct") or 0.0)
            if size_pct <= 0 and act in ("SELL", "REDUCE"):
                size_pct = min(float(row.get("confidence_pct") or 0) * 0.25, self.settings.max_position_weight * 100.0)
            if size_pct <= 0:
                continue
            alloc_inr = req.budget_inr * (size_pct / 100.0)
            trade = self.storage.log_paper_trade(
                symbol=row["symbol"],
                timeframe=req.timeframe,
                horizon=req.horizon,
                action=act,
                entry_price=row["entry_price"],
                stop_loss=row["stop_loss"],
                target_price=row["target_price"],
                position_size_pct=size_pct,
                confidence_pct=row["confidence_pct"],
                z_score=row["z_score"],
                notes=f"autopilot|alloc_inr={alloc_inr:.2f}",
                currency=instrument_currency(row["symbol"]),
            )
            opened.append(trade)
            open_pairs.add((row["symbol"], req.timeframe))

        journal = self.get_paper_journal()
        return {
            "timeframe": req.timeframe,
            "horizon": req.horizon,
            "market": req.market,
            "budget_inr": req.budget_inr,
            "reconciled_now": rec.get("reconciled_now", 0),
            "opened_now": len(opened),
            "opened_trades": opened,
            "signals": [
                {"symbol": r["symbol"], "action": r["action"], "z_score": r["z_score"]}
                for r in scan.get("results", [])
            ],
            "journal_summary": journal["summary"],
        }

    def build_autonomous_portfolio(self, req: AutopilotPortfolioRequest) -> dict[str, Any]:
        """Autonomously allocate a set budget across optimized Stocks/Crypto + F&O/Crypto option legs."""
        if req.symbols:
            eq_syms = req.symbols
        elif req.market == "crypto":
            eq_syms = list(self.settings.crypto_ws_symbols) or ["BTC-USD", "ETH-USD", "SOL-USD"]
        elif req.market == "all":
            eq_syms = [s for s in self._default_watchlist() if not s.startswith("NSE_INDEX|")] + list(self.settings.crypto_ws_symbols)
        else:
            eq_syms = [s for s in self._default_watchlist() if not s.startswith("NSE_INDEX|")]
        if len(eq_syms) < 2:
            eq_syms = ["NSE_EQ|INE002A01018", "NSE_EQ|INE467B01029", "NSE_EQ|INE040A01034", "NSE_EQ|INE009A01021"]

        eq_budget = round(req.budget_inr * req.equity_split, 2)
        fno_budget = round(req.budget_inr - eq_budget, 2)
        open_pairs = {(t["symbol"], t["timeframe"]) for t in self.storage.list_paper_trades(status="OPEN", limit=200)}

        equity_legs = self._build_equity_legs(req, eq_syms, eq_budget, open_pairs) if eq_budget > 0 else []

        fno_legs: list[dict[str, Any]] = []
        notes: list[str] = []
        if fno_budget > 0:
            sleeves = [m for m in ("crypto", "nse") if req.market in (m, "all")]
            sleeve_budget = fno_budget / max(len(sleeves), 1)
            for sleeve in sleeves:
                builder = self._build_crypto_option_leg if sleeve == "crypto" else self._build_nse_option_leg
                try:
                    leg, note = builder(req, sleeve_budget, open_pairs)
                except Exception as exc:
                    leg, note = None, f"{sleeve.upper()} option sleeve skipped: {exc}"
                if leg is not None:
                    fno_legs.append(leg)
                if note:
                    notes.append(note)

        return {
            "budget_inr": req.budget_inr,
            "equity_budget_inr": eq_budget,
            "fno_budget_inr": fno_budget,
            "usd_inr_rate": self.settings.usd_inr_rate,
            "equity_allocated_inr": round(sum(l["allocated_inr"] for l in equity_legs), 2),
            "fno_allocated_inr": round(sum(l["allocated_inr"] for l in fno_legs), 2),
            "equity_legs": equity_legs,
            "fno_legs": fno_legs,
            "fno_note": " ".join(notes),
            "journal_summary": self.get_paper_journal()["summary"],
        }

    def _log_portfolio_trade(
        self,
        req: AutopilotPortfolioRequest,
        open_pairs: set[tuple[str, str]],
        symbol: str,
        action: str,
        entry: float,
        stop_loss: float,
        target: float,
        cost_inr: float,
        dec: dict[str, Any],
        tag: str,
        currency: str,
    ) -> None:
        if not req.log_paper_trades or (symbol, req.timeframe) in open_pairs:
            return
        self.storage.log_paper_trade(
            symbol=symbol,
            timeframe=req.timeframe,
            horizon=req.horizon,
            action=action,
            entry_price=entry,
            stop_loss=stop_loss,
            target_price=target,
            position_size_pct=round((cost_inr / req.budget_inr) * 100.0, 2),
            confidence_pct=dec["confidence_pct"],
            z_score=dec["z_score"],
            notes=f"{tag}|alloc_inr={cost_inr:.2f}",
            currency=currency,
        )
        open_pairs.add((symbol, req.timeframe))

    def _build_equity_legs(
        self,
        req: AutopilotPortfolioRequest,
        symbols: list[str],
        budget_inr: float,
        open_pairs: set[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        """Size BUY-only stock/crypto legs from optimizer weights; USD prices are converted to INR."""
        opt = self.optimize(
            OptimizeRequest(symbols=symbols, horizon=req.horizon, timeframe=req.timeframe, use_timesfm=True)
        )
        legs: list[dict[str, Any]] = []
        for sym, w in (opt.get("weights") or {}).items():
            w_val = float(w)
            if w_val <= 0.01:
                continue
            dec = self.make_decision(symbol=sym, horizon=req.horizon, timeframe=req.timeframe, include_fno=False)
            if str(dec["action"]) in NON_ENTRY_ACTIONS:
                continue
            currency = instrument_currency(sym)
            entry = float(dec["entry_price"])
            entry_inr = self._to_inr(entry, currency)
            alloc_inr = budget_inr * w_val
            if entry_inr <= 0:
                continue
            qty: float = round(alloc_inr / entry_inr, 6) if currency == "USD" else int(alloc_inr // entry_inr)
            if qty <= 0:
                continue
            cost_inr = round(qty * entry_inr, 2)
            legs.append(
                {
                    "symbol": sym,
                    "weight": round(w_val, 4),
                    "quantity": qty,
                    "currency": currency,
                    "entry_price": entry,
                    "stop_loss": dec["stop_loss"],
                    "target_price": dec["target_price"],
                    "allocated_inr": cost_inr,
                    "action": dec["action"],
                }
            )
            self._log_portfolio_trade(
                req, open_pairs, sym, str(dec["action"]), entry, dec["stop_loss"], dec["target_price"],
                cost_inr, dec, "portfolio_eq", currency,
            )
        return legs

    def _build_crypto_option_leg(
        self, req: AutopilotPortfolioRequest, budget_inr: float, open_pairs: set[tuple[str, str]]
    ) -> tuple[dict[str, Any] | None, str]:
        """Buy whole units of the ATM Deribit BTC option (USD premium converted to INR)."""
        dec = self.make_decision(symbol="BTC-USD", horizon=req.horizon, timeframe=req.timeframe, include_fno=False)
        if str(dec["action"]) == "HOLD":
            return None, "Crypto option sleeve skipped: BTC decision is HOLD."
        bias = "CE" if float(dec.get("z_score") or 0.0) >= 0 else "PE"
        opt = fetch_deribit_atm_option("BTC", bias=bias)
        if not opt or opt["premium"] <= 0:
            return None, "Crypto option sleeve skipped: no live Deribit ATM premium."
        premium_inr = self._to_inr(opt["premium"], "USD")
        units = int(budget_inr // premium_inr)
        if units < 1:
            return None, f"Crypto option sleeve skipped: budget ₹{budget_inr:,.0f} < 1 contract (₹{premium_inr:,.0f})."
        cost_inr = round(units * premium_inr, 2)
        leg = {**opt, "currency": "USD", "units": units, "allocated_inr": cost_inr}
        self._log_portfolio_trade(
            req, open_pairs, opt["instrument"], f"BUY {bias}", opt["premium"],
            round(opt["premium"] * NSE_OPTION_SL_FRACTION, 2), round(opt["premium"] * NSE_OPTION_TARGET_MULTIPLE, 2),
            cost_inr, dec, "portfolio_crypto_opt", "USD",
        )
        return leg, ""

    def _build_nse_option_leg(
        self, req: AutopilotPortfolioRequest, budget_inr: float, open_pairs: set[tuple[str, str]]
    ) -> tuple[dict[str, Any] | None, str]:
        """Buy whole lots of the ATM NSE option, keyed by its real Upstox instrument_key."""
        dec = self.make_decision(symbol=req.fno_underlying, horizon=req.horizon, timeframe=req.timeframe, include_fno=True)
        if str(dec["action"]) == "HOLD":
            return None, "NSE F&O sleeve skipped: underlying decision is HOLD."
        chain = self.get_option_chain(req.fno_underlying, window_strikes=3)
        atm_strike = float(chain["atm_strike"])
        strikes = chain.get("strikes") or []
        atm_row = next((r for r in strikes if float(r["strike"]) == atm_strike), None)
        if atm_row is None:
            return None, "NSE F&O sleeve skipped: ATM strike missing from chain."
        bias = "CE" if float(dec.get("z_score") or 0.0) >= 0 else "PE"
        side = bias.lower()
        opt_px = float(atm_row[f"{side}_ltp"])
        inst_key = atm_row.get(f"{side}_instrument_key")
        if opt_px <= 0:
            return None, "NSE F&O sleeve skipped: ATM option premium is 0 outside market hours."
        if not inst_key:
            return None, "NSE F&O sleeve skipped: option instrument_key missing from chain payload."
        lot_size = self.feed_router.upstox.fetch_option_lot_size(req.fno_underlying, str(chain.get("expiry", "")), inst_key)
        if not lot_size:
            return None, f"NSE F&O sleeve skipped: lot size unavailable for {inst_key}."
        lot_cost = opt_px * lot_size
        lots = int(budget_inr // lot_cost)
        if lots < 1:
            return None, f"NSE F&O sleeve skipped: budget ₹{budget_inr:,.0f} < 1 lot (₹{lot_cost:,.0f} = {lot_size} x ₹{opt_px:,.2f})."
        units = lots * lot_size
        cost_inr = round(units * opt_px, 2)
        leg = {
            "instrument": inst_key,
            "instrument_key": inst_key,
            "label": f"{req.fno_underlying}:{int(atm_strike)}{bias}:{chain.get('expiry', '')}",
            "currency": "INR",
            "option_type": bias,
            "strike": atm_strike,
            "expiry": chain.get("expiry"),
            "premium": opt_px,
            "lot_size": lot_size,
            "lots": lots,
            "units": units,
            "allocated_inr": cost_inr,
            "delta": atm_row[f"{side}_delta"],
            "iv": atm_row[f"{side}_iv"],
            "pcr_oi": chain.get("pcr_oi"),
            "max_pain": chain.get("max_pain"),
        }
        self._log_portfolio_trade(
            req, open_pairs, inst_key, f"BUY {bias}", opt_px,
            round(opt_px * NSE_OPTION_SL_FRACTION, 2), round(opt_px * NSE_OPTION_TARGET_MULTIPLE, 2),
            cost_inr, dec, "portfolio_fno", "INR",
        )
        return leg, ""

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

"""Forecasts and decisions: ensemble prediction, decision engine, screener, confluence, optimizer, backtests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.backtest.walk_forward import compute_accuracy_progression, run_walk_forward_backtest
from app.data.features import build_stationary_features, detect_corporate_action_jumps
from app.data.timeframes import bars_per_year, is_crypto_symbol
from app.engine.base import EngineState
from app.models.auto_corrector import AdaptiveState
from app.models.decision import combine_timeframe_decisions, evaluate_decision
from app.models.ensemble import combine_forecasts
from app.models.stationarity import check_stationarity
from app.models.volatility import estimate_conditional_volatility
from app.portfolio.optimizer import optimize_portfolio
from app.schemas import ConfluenceRequest, OptimizeRequest, ScreenRequest, StockPredictRequest


class ForecastingMixin(EngineState):
    """Forecasts and decisions: ensemble prediction, decision engine, screener, confluence, optimizer, backtests."""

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

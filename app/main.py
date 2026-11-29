"""FastAPI application for BlogsPro Heavy Math, Statistical & TimesFM Stock Engine."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator, Union

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.data.crypto_feed import stream_coinbase_ticks
from app.data.instruments import InstrumentCatalog
from app.data.upstox_feed import parse_upstox_tick_payload
from app.models.options import black_scholes_greeks
from app.schemas import (
    AlgoOrderRequest,
    AutopilotPortfolioRequest,
    AutopilotRunRequest,
    BacktestRequest,
    ConfluenceRequest,
    DecisionRequest,
    ExecuteDecisionRequest,
    FeedBatchRequest,
    LLMScoreRequest,
    LegacyPredictRequest,
    OptimizeRequest,
    PaperTradeRequest,
    PredictResponse,
    ReconcileJournalRequest,
    RollbackRequest,
    ScreenRequest,
    StockPredictRequest,
    SyncRequest,
    TrainRequest,
)
from app.service import EngineService

# Enforce OCI 4-OCPU thread caps before heavy numeric imports
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")


@lru_cache(maxsize=1)
def get_service() -> EngineService:
    """Return singleton EngineService instance."""
    return EngineService()


@lru_cache(maxsize=1)
def get_catalog() -> InstrumentCatalog:
    """Return singleton Upstox NSE/BSE instrument catalog."""
    svc = get_service()
    return InstrumentCatalog(cache_path=svc.settings.db_path.parent / "instruments_cache.json")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage Upstox V3 and 24/7 Coinbase Crypto WebSocket background ingestion tasks."""
    svc = get_service()
    stop_event = asyncio.Event()
    ws_task: asyncio.Task[None] | None = None
    crypto_task: asyncio.Task[None] | None = None

    if svc.settings.enable_upstox_ws and svc.settings.upstox_access_token and svc.settings.upstox_ws_instruments:
        async def _on_tick(msg: bytes | str) -> None:
            feeds = parse_upstox_tick_payload(msg)
            svc.ingest_ticks(feeds)

        ws_task = asyncio.create_task(
            svc.feed_router.upstox.stream_live_ticks(
                instrument_keys=list(svc.settings.upstox_ws_instruments),
                on_message=_on_tick,
                stop_event=stop_event,
            )
        )

    if svc.settings.enable_crypto_ws and svc.settings.crypto_ws_symbols:
        async def _on_crypto_feeds(feeds: dict[str, object]) -> None:
            svc.ingest_ticks(feeds)

        crypto_task = asyncio.create_task(
            stream_coinbase_ticks(
                product_ids=list(svc.settings.crypto_ws_symbols),
                on_feeds=_on_crypto_feeds,
                stop_event=stop_event,
            )
        )

    try:
        yield
    finally:
        stop_event.set()
        for task in (ws_task, crypto_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass


app = FastAPI(title="BlogsPro Quantitative Stock Engine", version="1.1.0", lifespan=lifespan)
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).resolve().parent / "static")),
    name="static",
)


@app.get("/")
def home() -> dict[str, str]:
    """Root health endpoint."""
    return {"message": "working"}


@app.get("/ui", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    """Serve the interactive quantitative analysis web UI."""
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/instruments")
def instruments(q: str = "", exchange: str = "ALL", limit: int = 30) -> dict[str, object]:
    """Search Upstox NSE/BSE equity and index instruments."""
    safe_limit = max(1, min(limit, 100))
    return get_catalog().search(query=q, exchange=exchange, limit=safe_limit)


@app.get("/adaptive-status")
def adaptive_status(symbol: str, horizon: int = 1, timeframe: str = "1d") -> dict[str, object]:
    """Return Adaptive Alpha auto-correction state for a symbol."""
    return get_service().reconcile_adaptive_alpha(symbol=symbol, horizon=horizon, timeframe=timeframe)


@app.get("/chart-spec")
def chart_spec(
    symbol: str, timeframe: str = "1d", horizon: int = 5, kind: str = "candlestick"
) -> dict[str, object]:
    """Return a BlogsPro chart-engine spec (candlestick or forecast line)."""
    try:
        return get_service().build_chart_spec(symbol=symbol, timeframe=timeframe, horizon=horizon, kind=kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/fno/chain")
def fno_chain(underlying: str = "NSE_INDEX|Nifty 50", expiry: str | None = None, window: int = 10) -> dict[str, object]:
    """Fetch live Upstox F&O option chain with PCR, Max Pain, ATM Straddle, and Greeks."""
    try:
        return get_service().get_option_chain(underlying=underlying, expiry=expiry, window_strikes=window)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/fno/bs")
def fno_black_scholes(
    spot: float, strike: float, days: float = 7.0, iv: float = 0.15, rate: float = 0.065, option_type: str = "CE"
) -> dict[str, float]:
    """Compute Black-Scholes option price and analytical Greeks."""
    return black_scholes_greeks(
        spot=spot, strike=strike, t_years=days / 365.0, r=rate, sigma=iv, option_type=option_type
    )


@app.get("/performance")
def performance(symbol: str = "NSE_EQ|INE002A01018", horizon: int = 1, timeframe: str = "1d") -> dict[str, object]:
    """Return real-market accuracy progression and BlogsPro chart specs."""
    try:
        return get_service().get_performance_dashboard(symbol=symbol, horizon=horizon, timeframe=timeframe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/token-status")
def token_status() -> dict[str, object]:
    """Return Upstox JWT expiry status without exposing the token."""
    return get_service().feed_router.upstox.inspect_token_status()


@app.get("/health")
def health() -> dict[str, object]:
    """Detailed runtime capability status."""
    svc = get_service()
    tok = svc.feed_router.upstox.inspect_token_status()
    return {
        "status": "ok",
        "timesfm_enabled": svc.settings.enable_timesfm,
        "upstox_configured": svc.settings.upstox_access_token is not None,
        "upstox_ws_enabled": svc.settings.enable_upstox_ws,
        "crypto_ws_enabled": svc.settings.enable_crypto_ws,
        "groq_sidecar_enabled": svc.settings.enable_groq_sidecar and (svc.settings.groq_api_key is not None),
        "upstox_token_status": tok,
        "cpu_threads": svc.settings.cpu_threads,
    }


@app.post("/feed")
def feed(req: FeedBatchRequest) -> dict[str, object]:
    """Ingest OHLCV bars or pull from Upstox V3 / yfinance into the buffer."""
    try:
        return get_service().ingest_feed(req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/train")
def train(req: TrainRequest) -> dict[str, object]:
    """Train or drift-check retrain model for a symbol."""
    try:
        return get_service().train_symbol(
            req.symbol, horizon=req.horizon, force=req.force, timeframe=req.timeframe
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/rollback")
def rollback(req: RollbackRequest) -> dict[str, object]:
    """Roll back active model to the previous version."""
    try:
        return get_service().rollback(req.symbol, horizon=req.horizon, timeframe=req.timeframe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse)
def predict(data: Union[LegacyPredictRequest, StockPredictRequest]) -> PredictResponse:
    """Predict mean + variance for legacy {x1, x2, x3} or stock symbol payloads."""
    if isinstance(data, LegacyPredictRequest):
        mean = data.x1 + data.x2 + data.x3
        variance = float(np.var([data.x1, data.x2, data.x3]))
        return PredictResponse(mean=mean, variance=variance)

    try:
        result = get_service().predict_stock(data)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/decision")
def decision(req: DecisionRequest) -> dict[str, object]:
    """Return actionable BUY/HOLD/SELL decision, Half-Kelly size, and risk brackets."""
    try:
        return get_service().make_decision(
            symbol=req.symbol,
            horizon=req.horizon,
            timeframe=req.timeframe,
            cost_bps=req.cost_bps,
            max_weight=req.max_weight,
            max_cvar_95=req.max_cvar_95,
            include_fno=req.include_fno,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sync")
def sync_watchlist(req: SyncRequest) -> dict[str, object]:
    """Sync watchlist market bars, reconcile Adaptive Alpha, and run drift-checked retraining."""
    try:
        return get_service().sync_watchlist(
            symbols=req.symbols,
            horizon=req.horizon,
            timeframe=req.timeframe,
            lookback_days=req.lookback_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/screen")
def screen_universe(req: ScreenRequest) -> dict[str, object]:
    """Screen and rank watchlist or custom symbols by quantitative SNR and risk/reward."""
    try:
        return get_service().screen_universe(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/decision/confluence")
def decision_confluence(req: ConfluenceRequest) -> dict[str, object]:
    """Return multi-timeframe (15m + 1h + 1d) weighted consensus decision."""
    try:
        return get_service().confluence_decision(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/journal/trade")
def log_journal_trade(req: PaperTradeRequest) -> dict[str, object]:
    """Log a triggered decision into the Paper Trade Journal."""
    return get_service().record_paper_trade(req)


@app.get("/journal/trades")
def list_journal_trades(status: str | None = None, limit: int = 100) -> dict[str, object]:
    """List paper trades and realized hit-rate summary."""
    return get_service().get_paper_journal(status=status, limit=max(1, min(limit, 500)))


@app.post("/journal/reconcile")
def reconcile_journal(req: ReconcileJournalRequest) -> dict[str, object]:
    """Reconcile open paper trades against latest market bars for Target/SL hits."""
    return get_service().reconcile_paper_trades(symbol=req.symbol)


@app.get("/algo/account")
def algo_account() -> dict[str, object]:
    """Return Upstox funds/margin, positions, holdings, order book, and kill-switch state."""
    return get_service().get_algo_account()


@app.post("/algo/order")
def algo_place_order(req: AlgoOrderRequest) -> dict[str, object]:
    """Dry-run or execute an Upstox V3 order (requires ALGO_LIVE_TRADING=true and confirm_live=true for live)."""
    try:
        return get_service().place_algo_order(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Upstream Upstox order API error") from exc


@app.delete("/algo/order/{order_id}")
def algo_cancel_order(order_id: str, confirm_live: bool = False) -> dict[str, object]:
    """Cancel an open Upstox V3 order."""
    clean_id = order_id.strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="order_id must not be empty")
    try:
        return get_service().cancel_algo_order(order_id=clean_id, confirm_live=confirm_live)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Upstream Upstox cancel API error") from exc


@app.post("/algo/execute-decision")
def algo_execute_decision(req: ExecuteDecisionRequest) -> dict[str, object]:
    """Auto-size and dry-run/place an Upstox V3 order from the Decision Engine."""
    try:
        return get_service().execute_decision_order(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Upstream Upstox order API error") from exc


@app.get("/ticks")
def get_ticks(symbol: str | None = None, limit: int = 100) -> dict[str, object]:
    """Return live WebSocket/quote tick-level data for a symbol or all active symbols."""
    return get_service().get_live_ticks(symbol=symbol, limit=max(1, min(limit, 500)))


@app.get("/ticks/stream")
async def stream_ticks(symbol: str | None = None) -> StreamingResponse:
    """Continuous Server-Sent Events (SSE) stream of live exchange ticks."""
    import json as _json

    async def _gen() -> AsyncIterator[str]:
        svc = get_service()
        last_sent = ""
        for _ in range(3600):
            payload = svc.get_live_ticks(symbol=symbol, limit=5)
            encoded = _json.dumps(payload)
            if encoded != last_sent:
                last_sent = encoded
                yield f"data: {encoded}\n\n"
            else:
                yield ": heartbeat\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ticks/ingest")
def ingest_ticks(payload: dict[str, object]) -> dict[str, object]:
    """Ingest decoded Upstox feed ticks into the live tick buffer and OHLCV storage."""
    feeds = payload.get("feeds", payload)
    if not isinstance(feeds, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object of {symbol: feed_entry}")
    return get_service().ingest_ticks(feeds)


@app.post("/autopilot/run")
def autopilot_run(req: AutopilotRunRequest) -> dict[str, object]:
    """Run one autonomous paper-trading scan, entry, and tick reconciliation cycle."""
    return get_service().run_autopilot_cycle(req)


@app.post("/autopilot/build-portfolio")
def autopilot_build_portfolio(req: AutopilotPortfolioRequest) -> dict[str, object]:
    """Autonomously allocate a set budget across optimized Stocks + F&O option legs."""
    try:
        return get_service().build_autonomous_portfolio(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/llm/score")
async def llm_score(req: LLMScoreRequest) -> dict[str, object]:
    """Score news/filing/macro text via async GroqCloud sidecar and persist with TTL."""
    return await get_service().score_llm_text(req)


@app.get("/llm/signals")
def llm_signals(symbol: str | None = None, limit: int = 50) -> dict[str, object]:
    """List recent Groq LLM sidecar signals and active TTL-decayed signal for a symbol."""
    return get_service().get_llm_signals(symbol=symbol, limit=max(1, min(limit, 200)))


@app.post("/optimize")
def optimize(req: OptimizeRequest) -> dict[str, object]:
    """Optimize portfolio weights using Ledoit-Wolf covariance and mean-variance utility."""
    try:
        return get_service().optimize(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/backtest")
def backtest(req: BacktestRequest) -> dict[str, object]:
    """Run causal walk-forward quantitative backtest."""
    try:
        return get_service().backtest(
            symbol=req.symbol,
            horizon=req.horizon,
            train_window=req.train_window,
            step_size=req.step_size,
            cost_bps=req.cost_bps,
            timeframe=req.timeframe,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

"""FastAPI application for BlogsPro Heavy Math, Statistical & TimesFM Stock Engine."""

from __future__ import annotations

import os

# Cap BLAS/OpenMP threads before numpy/torch load: 3 compute threads leave 1 OCPU for the event loop
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import AsyncIterator, Literal, Union  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import requests  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import HTMLResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.data.crypto_feed import stream_coinbase_ticks  # noqa: E402
from app.data.instruments import InstrumentCatalog  # noqa: E402
from app.data.upstox_feed import parse_upstox_tick_payload  # noqa: E402
from app.errors import DuplicateOrderError, TradingHaltedError  # noqa: E402
from app.models.options import black_scholes_greeks  # noqa: E402
from app.optimizer.schemas import PlanRequest  # noqa: E402
from app.regime.cache import REGIME_HISTORY_CACHE  # noqa: E402
from app.regime.config import DEFAULT_STRESS_POLICY, MARKET_TIMEZONE  # noqa: E402
from app.regime.state import TermInputs, state_from_snapshot  # noqa: E402
from app.regime.store import UniverseStore  # noqa: E402
from app.risk.ledger import build_ledger  # noqa: E402
from app.risk.schemas import RiskLedgerRequest  # noqa: E402
from app.schemas import (  # noqa: E402
    AlgoOrderRequest,
    AutopilotPortfolioRequest,
    AutopilotRunRequest,
    BacktestRequest,
    ConfluenceRequest,
    DecisionRequest,
    ExecuteDecisionRequest,
    FeedBatchRequest,
    KillSwitchRequest,
    LegacyPredictRequest,
    LLMScoreRequest,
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
from app.security import check_api_key, check_execution_key  # noqa: E402
from app.service import EngineService  # noqa: E402

logger = logging.getLogger(__name__)

LIVE_FLUSH_INTERVAL_SEC = 5.0
SSE_POLL_INTERVAL_SEC = 1.0


@lru_cache(maxsize=1)
def get_service() -> EngineService:
    """Return singleton EngineService instance."""
    return EngineService()


@lru_cache(maxsize=1)
def get_catalog() -> InstrumentCatalog:
    """Return singleton Upstox NSE/BSE instrument catalog."""
    svc = get_service()
    return InstrumentCatalog(cache_path=svc.settings.db_path.parent / "instruments_cache.json")


def _is_prototype() -> bool:
    return get_service().settings.auth_mode == "prototype"


def require_api_key(request: Request) -> None:
    """Dependency for analysis/paper routes: key enforced when configured; open in prototype mode."""
    if _is_prototype():
        return
    check_api_key(request.headers, get_service().settings.api_key)


def require_private_key(request: Request) -> None:
    """Dependency for broker account data and the kill switch: key enforced when configured, in every mode."""
    check_api_key(request.headers, get_service().settings.api_key)


def require_execution_key(request: Request) -> None:
    """Dependency for order cancels: key required in every mode, and disabled (503) when it is unset."""
    check_execution_key(request.headers, get_service().settings.api_key)


def require_scoring_key(request: Request) -> None:
    """Dependency for Groq scoring (spends API quota): execution-level key, open in prototype mode."""
    if _is_prototype():
        return
    check_execution_key(request.headers, get_service().settings.api_key)


def guard_order(request: Request, dry_run: bool) -> None:
    """Order routes: prototype mode lets dry runs through keyless; live orders always need the key."""
    if dry_run and _is_prototype():
        return
    check_execution_key(request.headers, get_service().settings.api_key)


AUTH = [Depends(require_api_key)]
PRIVATE_AUTH = [Depends(require_private_key)]
EXEC_AUTH = [Depends(require_execution_key)]
SCORING_AUTH = [Depends(require_scoring_key)]


async def _persist_live_state_loop(svc: EngineService, stop_event: asyncio.Event) -> None:
    """Flush in-memory tick snapshots to SQLite and reconcile paper trades off the event loop."""
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=LIVE_FLUSH_INTERVAL_SEC)
        except asyncio.TimeoutError:
            pass
        try:
            await asyncio.to_thread(svc.flush_live_state)
        except Exception:
            logger.exception("Live state flush failed; will retry next interval")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run Upstox V3 + Coinbase WebSocket ingestion and the throttled persistence loop."""
    svc = get_service()
    stop_event = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []

    if svc.settings.enable_upstox_ws and svc.settings.upstox_access_token and svc.settings.upstox_ws_instruments:
        async def _on_tick(msg: bytes | str) -> None:
            svc.tick_aggregator.ingest_feeds(parse_upstox_tick_payload(msg))

        tasks.append(
            asyncio.create_task(
                svc.feed_router.upstox.stream_live_ticks(
                    instrument_keys=list(svc.settings.upstox_ws_instruments),
                    on_message=_on_tick,
                    stop_event=stop_event,
                )
            )
        )

    if svc.settings.enable_crypto_ws and svc.settings.crypto_ws_symbols:
        async def _on_crypto_feeds(feeds: dict[str, object]) -> None:
            svc.tick_aggregator.ingest_feeds(feeds)

        tasks.append(
            asyncio.create_task(
                stream_coinbase_ticks(
                    product_ids=list(svc.settings.crypto_ws_symbols),
                    on_feeds=_on_crypto_feeds,
                    stop_event=stop_event,
                )
            )
        )

    if tasks:
        tasks.append(asyncio.create_task(_persist_live_state_loop(svc, stop_event)))

    try:
        yield
    finally:
        stop_event.set()
        for task in tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await svc.llm_sidecar.aclose()


app = FastAPI(title="BlogsPro Quantitative Stock Engine", version="1.2.0", lifespan=lifespan)
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).resolve().parent / "static")),
    name="static",
)


# --- Public read-only surface ------------------------------------------------------------------


@app.get("/")
def home() -> dict[str, str]:
    """Root health endpoint."""
    return {"message": "working"}


@app.api_route("/ui", methods=["GET", "HEAD"], response_class=HTMLResponse)
def ui() -> HTMLResponse:
    """Serve the interactive quantitative analysis web UI."""
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/instruments")
def instruments(q: str = "", exchange: str = "ALL", limit: int = 30) -> dict[str, object]:
    """Search Upstox NSE/BSE equity and index instruments."""
    safe_limit = max(1, min(limit, 100))
    return get_catalog().search(query=q, exchange=exchange, limit=safe_limit)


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
        "auth_required": svc.settings.api_key is not None,
        "auth_mode": svc.settings.auth_mode,
        "trading_halted": svc.runtime_trading_halted,
        "upstox_token_status": tok,
        "cpu_threads": svc.settings.cpu_threads,
    }


# --- Read-only market analytics (GET, no state change) --------------------------------------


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


@app.get("/journal/trades")
def list_journal_trades(status: str | None = None, limit: int = 100) -> dict[str, object]:
    """List paper trades and realized hit-rate summary."""
    return get_service().get_paper_journal(status=status, limit=max(1, min(limit, 500)))


@app.get("/ticks")
def get_ticks(symbol: str | None = None, limit: int = 100) -> dict[str, object]:
    """Return live WebSocket/quote tick-level data for a symbol or all active symbols."""
    return get_service().get_live_ticks(symbol=symbol, limit=max(1, min(limit, 500)))


@app.get("/ticks/stream")
async def stream_ticks(request: Request, symbol: str | None = None) -> StreamingResponse:
    """Continuous Server-Sent Events (SSE) stream of live exchange ticks until the client disconnects."""

    async def _gen() -> AsyncIterator[str]:
        svc = get_service()
        last_sent = ""
        while not await request.is_disconnected():
            payload = await asyncio.to_thread(svc.get_live_ticks, symbol, 5)
            encoded = json.dumps(payload)
            if encoded != last_sent:
                last_sent = encoded
                yield f"data: {encoded}\n\n"
            else:
                yield ": heartbeat\n\n"
            await asyncio.sleep(SSE_POLL_INTERVAL_SEC)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Authenticated state-changing & compute routes ------------------------------------------


@app.post("/feed", dependencies=AUTH)
def feed(req: FeedBatchRequest) -> dict[str, object]:
    """Ingest OHLCV bars or pull from Upstox V3 / yfinance into the buffer."""
    try:
        return get_service().ingest_feed(req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/train", dependencies=AUTH)
def train(req: TrainRequest) -> dict[str, object]:
    """Train or drift-check retrain model for a symbol."""
    try:
        return get_service().train_symbol(
            req.symbol, horizon=req.horizon, force=req.force, timeframe=req.timeframe
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/rollback", dependencies=AUTH)
def rollback(req: RollbackRequest) -> dict[str, object]:
    """Roll back active model to the previous version."""
    try:
        return get_service().rollback(req.symbol, horizon=req.horizon, timeframe=req.timeframe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse, dependencies=AUTH)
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


@app.post("/decision", dependencies=AUTH)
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


@app.post("/sync", dependencies=AUTH)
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


@app.post("/screen", dependencies=AUTH)
def screen_universe(req: ScreenRequest) -> dict[str, object]:
    """Screen and rank watchlist or custom symbols by quantitative SNR and risk/reward."""
    try:
        return get_service().screen_universe(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/decision/confluence", dependencies=AUTH)
def decision_confluence(req: ConfluenceRequest) -> dict[str, object]:
    """Return multi-timeframe (15m + 1h + 1d) weighted consensus decision."""
    try:
        return get_service().confluence_decision(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/journal/trade", dependencies=AUTH)
def log_journal_trade(req: PaperTradeRequest) -> dict[str, object]:
    """Log a triggered decision into the Paper Trade Journal."""
    try:
        return get_service().record_paper_trade(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/journal/reconcile", dependencies=AUTH)
def reconcile_journal(req: ReconcileJournalRequest) -> dict[str, object]:
    """Reconcile open paper trades against latest market bars for Target/SL hits."""
    return get_service().reconcile_paper_trades(symbol=req.symbol)


@app.post("/ticks/ingest", dependencies=AUTH)
def ingest_ticks(payload: dict[str, object]) -> dict[str, object]:
    """Ingest decoded Upstox feed ticks into the live tick buffer and intraday snapshot store."""
    feeds = payload.get("feeds", payload)
    if not isinstance(feeds, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object of {symbol: feed_entry}")
    return get_service().ingest_ticks(feeds)


@app.post("/autopilot/run", dependencies=AUTH)
def autopilot_run(req: AutopilotRunRequest) -> dict[str, object]:
    """Run one autonomous paper-trading scan, entry, and tick reconciliation cycle."""
    try:
        return get_service().run_autopilot_cycle(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/autopilot/build-portfolio", dependencies=AUTH)
def autopilot_build_portfolio(req: AutopilotPortfolioRequest) -> dict[str, object]:
    """Autonomously allocate a set budget across optimized Stocks + F&O option legs."""
    try:
        return get_service().build_autonomous_portfolio(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/llm/signals", dependencies=AUTH)
def llm_signals(symbol: str | None = None, limit: int = 50) -> dict[str, object]:
    """List recent Groq LLM sidecar signals and active TTL-decayed signal for a symbol."""
    return get_service().get_llm_signals(symbol=symbol, limit=max(1, min(limit, 200)))


@app.post("/optimize", dependencies=AUTH)
def optimize(req: OptimizeRequest) -> dict[str, object]:
    """Optimize portfolio weights using Ledoit-Wolf covariance and mean-variance utility."""
    try:
        return get_service().optimize(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/backtest", dependencies=AUTH)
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


# --- Broker account, execution & kill switch -------------------------------------------------


def _order_http_error(exc: Exception) -> HTTPException:
    """Map order-path domain errors to HTTP status codes."""
    if isinstance(exc, DuplicateOrderError):
        return HTTPException(status_code=409, detail={"message": str(exc), "existing": exc.existing})
    if isinstance(exc, TradingHaltedError):
        return HTTPException(status_code=423, detail=str(exc))
    if isinstance(exc, requests.RequestException):
        return HTTPException(status_code=502, detail="Upstream Upstox order API error")
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/algo/account", dependencies=PRIVATE_AUTH)
def algo_account() -> dict[str, object]:
    """Return Upstox funds/margin, positions, holdings, order book, and kill-switch state."""
    return get_service().get_algo_account()


@app.post("/risk/ledger", dependencies=PRIVATE_AUTH)
def risk_ledger(req: RiskLedgerRequest) -> dict[str, object]:
    """Read-only unified risk report: exposure, margin, stress grid and active sleeves. Never trades."""
    try:
        return build_ledger(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/regime/state", dependencies=AUTH)
def regime_state_route(
    iv_near: float | None = Query(default=None, gt=0, le=5),
    iv_next: float | None = Query(default=None, gt=0, le=5),
    iv_month_after: float | None = Query(default=None, gt=0, le=5),
    dte_near: float | None = Query(default=None, ge=0, le=120),
    f_near: float | None = Query(default=None, gt=0),
    f_next: float | None = Query(default=None, gt=0),
    days_between: float | None = Query(default=None, gt=0, le=400),
    stress_policy: Literal["spec", "trim", "trend_gated"] | None = None,
) -> dict[str, object]:
    """Read-only breadth / persistence / term-structure regime state from the stored EOD universe.

    stress_policy overrides ENGINE_STRESS_POLICY for this call (default trend_gated).
    """
    store = UniverseStore(get_service().settings.db_path)
    term = TermInputs(iv_near, iv_next, iv_month_after, dte_near, f_near, f_next, days_between)
    policy = stress_policy or DEFAULT_STRESS_POLICY
    try:
        snapshot = REGIME_HISTORY_CACHE.get(store, policy)
        return state_from_snapshot(snapshot, term, policy)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _live_regime(policy: str) -> dict[str, object] | None:
    """Latest regime state for the planner; None (logged) when the stored universe can't produce one."""
    store = UniverseStore(get_service().settings.db_path)
    try:
        return state_from_snapshot(REGIME_HISTORY_CACHE.get(store, policy), TermInputs(), policy)
    except ValueError:
        logger.exception("portfolio plan: live regime state unavailable")
        return None


@app.post("/portfolio/plan", dependencies=PRIVATE_AUTH)
def portfolio_plan(req: PlanRequest) -> dict[str, object]:
    """Paper-mode plan (spec 5, 6, 9): continuous optimum, whole-lot targets under every hard limit,
    exact FIFO tax and paper orders. RISK_BREACH puts the plan in protect mode. Never places orders."""
    try:
        from app.optimizer.paper import (
            run_paper_plan,  # cvxpy loads on first use, not at boot
        )
    except ImportError as exc:
        logger.exception("portfolio plan: optimizer dependencies missing")
        raise HTTPException(status_code=503, detail="optimizer unavailable: solver not installed") from exc
    needs_live = req.needs_regime or req.vts is None
    live = _live_regime(req.stress_policy or DEFAULT_STRESS_POLICY) if needs_live else None
    try:
        return run_paper_plan(req, live, datetime.now(ZoneInfo(MARKET_TIMEZONE)).date())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/algo/kill-switch", dependencies=PRIVATE_AUTH)
def algo_kill_switch(req: KillSwitchRequest) -> dict[str, object]:
    """Halt (or resume) all new live orders immediately; optionally cancel open broker orders."""
    return get_service().set_trading_halted(halted=req.halted, cancel_open=req.cancel_open)


@app.post("/algo/order")
def algo_place_order(req: AlgoOrderRequest, request: Request) -> dict[str, object]:
    """Dry-run or execute an Upstox V3 order (requires ALGO_LIVE_TRADING=true and confirm_live=true for live)."""
    guard_order(request, req.dry_run)
    try:
        return get_service().place_algo_order(req)
    except (ValueError, TradingHaltedError, requests.RequestException) as exc:
        raise _order_http_error(exc) from exc


@app.delete("/algo/order/{order_id}", dependencies=EXEC_AUTH)
def algo_cancel_order(order_id: str, confirm_live: bool = False) -> dict[str, object]:
    """Cancel an open Upstox V3 order."""
    clean_id = order_id.strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="order_id must not be empty")
    try:
        return get_service().cancel_algo_order(order_id=clean_id, confirm_live=confirm_live)
    except (ValueError, requests.RequestException) as exc:
        raise _order_http_error(exc) from exc


@app.post("/algo/execute-decision")
def algo_execute_decision(req: ExecuteDecisionRequest, request: Request) -> dict[str, object]:
    """Auto-size and dry-run/place an Upstox V3 order from the Decision Engine."""
    guard_order(request, req.dry_run)
    try:
        return get_service().execute_decision_order(req)
    except (ValueError, TradingHaltedError, requests.RequestException) as exc:
        raise _order_http_error(exc) from exc


@app.post("/llm/score", dependencies=SCORING_AUTH)
async def llm_score(req: LLMScoreRequest) -> dict[str, object]:
    """Score news/filing/macro text via async GroqCloud sidecar and persist successful scores with TTL."""
    return await get_service().score_llm_text(req)

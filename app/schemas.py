"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class LegacyPredictRequest(BaseModel):
    """Backward-compatible generic 3-feature prediction request."""

    x1: float
    x2: float
    x3: float


class StockPredictRequest(BaseModel):
    """Quantitative stock return and uncertainty prediction request."""

    symbol: str = Field(..., min_length=1, description="Ticker or Upstox instrument_key")
    horizon: int = Field(default=1, ge=1, le=64)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    include_attributions: bool = True
    use_timesfm: bool | None = None


class OHLCVBarInput(BaseModel):
    """Single causal OHLCV bar for ingestion via /feed."""

    symbol: str = Field(..., min_length=1)
    ts: str = Field(..., description="ISO-8601 timestamp or YYYY-MM-DD")
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(default=0.0, ge=0)
    source: str = Field(default="manual")


class FeedBatchRequest(BaseModel):
    """Batch ingestion payload for /feed."""

    bars: list[OHLCVBarInput] = Field(default_factory=list)
    fetch_symbol: str | None = Field(
        default=None,
        description="Optional symbol/instrument_key to fetch from Upstox/yfinance directly",
    )
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    lookback_days: int = Field(default=365, ge=5, le=3650)


class TrainRequest(BaseModel):
    """Trigger training or drift-checked retraining for a symbol."""

    symbol: str = Field(..., min_length=1)
    horizon: int = Field(default=1, ge=1, le=20)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    force: bool = False


class OptimizeRequest(BaseModel):
    """Portfolio mean-variance + CVaR optimization request."""

    symbols: list[str] = Field(..., min_length=2, max_length=50)
    horizon: int = Field(default=1, ge=1, le=20)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    use_timesfm: bool | None = None
    risk_aversion: float = Field(default=2.5, gt=0)
    max_weight: float = Field(default=0.35, gt=0, le=1.0)
    lookback_days: int = Field(default=252, ge=60, le=1500)
    prev_weights: dict[str, float] | None = None
    turnover_penalty: float = Field(default=0.0, ge=0.0, le=1.0)


class RollbackRequest(BaseModel):
    """Rollback active model artifact to the previous version."""

    symbol: str = Field(..., min_length=1)
    horizon: int = Field(default=1, ge=1, le=20)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")


class BacktestRequest(BaseModel):
    """Walk-forward quantitative backtest request."""

    symbol: str = Field(..., min_length=1)
    horizon: int = Field(default=1, ge=1, le=20)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    train_window: int = Field(default=120, ge=60, le=1000)
    step_size: int = Field(default=5, ge=1, le=60)
    cost_bps: float = Field(default=15.0, ge=0, le=200)


class DecisionRequest(BaseModel):
    """Quantitative decision-maker request."""

    symbol: str = Field(..., min_length=1)
    horizon: int = Field(default=5, ge=1, le=64)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    cost_bps: float = Field(default=15.0, ge=0, le=200)
    max_weight: float = Field(default=0.35, gt=0, le=1.0)
    max_cvar_95: float = Field(default=0.12, gt=0, le=1.0)
    include_fno: bool = True


class SyncRequest(BaseModel):
    """Watchlist market sync and Adaptive Alpha reconciliation request."""

    symbols: list[str] | None = None
    horizon: int = Field(default=1, ge=1, le=20)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    lookback_days: int = Field(default=30, ge=5, le=3650)


class ScreenRequest(BaseModel):
    """Multi-stock universe screener request."""

    symbols: list[str] | None = None
    horizon: int = Field(default=5, ge=1, le=64)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    top_n: int = Field(default=10, ge=1, le=50)
    include_fno: bool = False


class ConfluenceRequest(BaseModel):
    """Multi-timeframe consensus decision request."""

    symbol: str = Field(..., min_length=1)
    horizon: int = Field(default=5, ge=1, le=64)
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "1d"])
    cost_bps: float = Field(default=15.0, ge=0, le=200)
    include_fno: bool = True


class PaperTradeRequest(BaseModel):
    """Log a triggered decision into the Paper Trade Journal."""

    symbol: str = Field(..., min_length=1)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    horizon: int = Field(default=5, ge=1, le=64)
    action: str = Field(..., min_length=1)
    entry_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    target_price: float = Field(..., gt=0)
    position_size_pct: float = Field(default=0.0, ge=0, le=100)
    confidence_pct: int = Field(default=50, ge=0, le=100)
    z_score: float = 0.0
    notes: str = ""
    currency: str | None = Field(
        default=None, pattern="^(INR|USD)$", description="Price currency; inferred from the symbol when omitted"
    )


class ReconcileJournalRequest(BaseModel):
    """Reconcile open paper trades against latest market bars."""

    symbol: str | None = None


class AlgoOrderRequest(BaseModel):
    """Upstox V3 algo order placement request with mandatory dry-run safety default."""

    instrument_token: str = Field(..., min_length=1)
    transaction_type: str = Field(..., pattern="^(BUY|SELL)$")
    quantity: int = Field(..., ge=1, le=100000)
    order_type: str = Field(default="MARKET", pattern="^(MARKET|LIMIT|SL|SL-M)$")
    product: str = Field(default="I", pattern="^(I|D)$")
    validity: str = Field(default="DAY", pattern="^(DAY|IOC)$")
    price: float = Field(default=0.0, ge=0.0)
    trigger_price: float = Field(default=0.0, ge=0.0)
    disclosed_quantity: int = Field(default=0, ge=0)
    is_amo: bool = False
    slice_order: bool = True
    tag: str = Field(default="blogspro_quant", max_length=40)
    dry_run: bool = True
    confirm_live: bool = False
    idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern="^[A-Za-z0-9_.:-]+$",
        description="Client-generated unique key; a reused key on a live order is rejected (HTTP 409)",
    )


class ExecuteDecisionRequest(BaseModel):
    """Auto-size and place/preview an Upstox V3 order from the quantitative Decision Engine."""

    symbol: str = Field(..., min_length=1)
    capital_inr: float = Field(..., gt=0, le=50000000)
    horizon: int = Field(default=5, ge=1, le=64)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    product: str = Field(default="I", pattern="^(I|D)$")
    order_type: str = Field(default="MARKET", pattern="^(MARKET|LIMIT)$")
    dry_run: bool = True
    confirm_live: bool = False
    idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern="^[A-Za-z0-9_.:-]+$",
        description="Client-generated unique key; a reused key on a live order is rejected (HTTP 409)",
    )


class KillSwitchRequest(BaseModel):
    """Runtime trading halt toggle; halting optionally cancels open broker orders."""

    halted: bool = True
    cancel_open: bool = False


class AutopilotRunRequest(BaseModel):
    """Autonomous paper-trading scan & reconciliation cycle request."""

    budget_inr: float = Field(default=100000.0, gt=0, le=50000000)
    horizon: int = Field(default=5, ge=1, le=64)
    timeframe: str = Field(default="1h", pattern="^(5m|15m|1h|1d|1w)$")
    market: str = Field(default="all", pattern="^(nse|crypto|all)$")
    symbols: list[str] | None = None


class AutopilotPortfolioRequest(BaseModel):
    """Autonomous budgeted Stock/Crypto + Options portfolio builder request."""

    budget_inr: float = Field(default=100000.0, gt=0, le=50000000)
    equity_split: float = Field(default=0.75, ge=0.0, le=1.0)
    horizon: int = Field(default=5, ge=1, le=64)
    timeframe: str = Field(default="1d", pattern="^(5m|15m|1h|1d|1w)$")
    market: str = Field(default="nse", pattern="^(nse|crypto|all)$")
    symbols: list[str] | None = None
    fno_underlying: str = Field(default="NSE_INDEX|Nifty 50", min_length=1)
    log_paper_trades: bool = True


class LLMScoreRequest(BaseModel):
    """Asynchronous GroqCloud unstructured-text regime & sentiment scoring request."""

    symbol: str = Field(..., min_length=1)
    text: str = Field(..., min_length=3, max_length=8000)
    published_at: str | None = None
    deep_reasoning: bool = False
    ttl_hours: float | None = Field(default=None, gt=0.0, le=72.0)


class PredictResponse(BaseModel):
    """Unified prediction response preserving mean and variance fields."""

    mean: float
    variance: float
    symbol: str | None = None
    horizon: int | None = None
    timeframe: str | None = None
    std_dev: float | None = None
    var_95: float | None = None
    cvar_95: float | None = None
    components: dict[str, Any] | None = None
    attributions: dict[str, float] | None = None
    stationarity: dict[str, Any] | None = None
    history_series: list[dict[str, Any]] | None = None
    forecast_band: dict[str, Any] | None = None
    forecast_path: list[dict[str, Any]] | None = None
    decision: dict[str, Any] | None = None

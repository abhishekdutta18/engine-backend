"""Runtime configuration for the quantitative stock analysis engine."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    db_path: Path
    upstox_access_token: str | None
    enable_upstox_ws: bool
    upstox_ws_instruments: tuple[str, ...]
    api_key: str | None
    enable_timesfm: bool
    timesfm_model_id: str
    timesfm_max_context: int
    timesfm_max_horizon: int
    cpu_threads: int
    buffer_train_threshold: int
    drift_psi_threshold: float
    drift_ks_alpha: float
    default_horizon_days: int
    risk_aversion: float
    max_position_weight: float
    transaction_cost_bps: float
    slippage_bps: float
    algo_live_trading: bool = False
    algo_max_order_value_inr: float = 100000.0
    enable_crypto_ws: bool = True
    crypto_ws_symbols: tuple[str, ...] = ("BTC-USD", "ETH-USD", "SOL-USD")
    groq_api_key: str | None = None
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_reasoning_model: str = "openai/gpt-oss-120b"
    groq_timeout_sec: float = 5.0
    groq_ttl_hours: float = 4.0
    enable_groq_sidecar: bool = True
    usd_inr_rate: float = 85.0
    # "strict": every protected route needs ENGINE_API_KEY. "prototype": analysis, paper trading, dry-run
    # orders and LLM scoring are keyless; live orders, cancels, kill switch and broker account still need it.
    auth_mode: str = "strict"


def load_settings() -> Settings:
    """Load settings from environment variables with OCI ARM64-safe defaults."""
    base_dir = Path(__file__).resolve().parent.parent
    try:
        from dotenv import load_dotenv

        load_dotenv(base_dir / ".env", override=False)
    except ImportError:
        pass
    default_db = base_dir / "data" / "engine.db"
    raw_ws_inst = os.getenv("UPSTOX_WS_INSTRUMENTS", "")
    ws_instruments = tuple(s.strip() for s in raw_ws_inst.split(",") if s.strip())
    return Settings(
        db_path=Path(os.getenv("ENGINE_DB_PATH", str(default_db))),
        upstox_access_token=os.getenv("UPSTOX_ACCESS_TOKEN") or None,
        enable_upstox_ws=os.getenv("ENABLE_UPSTOX_WS", "false").lower() in {"1", "true", "yes"},
        upstox_ws_instruments=ws_instruments,
        api_key=os.getenv("ENGINE_API_KEY") or None,
        enable_timesfm=os.getenv("ENABLE_TIMESFM", "false").lower() in {"1", "true", "yes"},
        timesfm_model_id=os.getenv("TIMESFM_MODEL_ID", "google/timesfm-2.5-200m-pytorch"),
        timesfm_max_context=int(os.getenv("TIMESFM_MAX_CONTEXT", "512")),
        timesfm_max_horizon=int(os.getenv("TIMESFM_MAX_HORIZON", "64")),
        cpu_threads=int(os.getenv("ENGINE_CPU_THREADS", "4")),
        buffer_train_threshold=int(os.getenv("BUFFER_TRAIN_THRESHOLD", "30")),
        drift_psi_threshold=float(os.getenv("DRIFT_PSI_THRESHOLD", "0.20")),
        drift_ks_alpha=float(os.getenv("DRIFT_KS_ALPHA", "0.01")),
        default_horizon_days=int(os.getenv("DEFAULT_HORIZON_DAYS", "1")),
        risk_aversion=float(os.getenv("RISK_AVERSION", "2.5")),
        max_position_weight=float(os.getenv("MAX_POSITION_WEIGHT", "0.35")),
        transaction_cost_bps=float(os.getenv("TRANSACTION_COST_BPS", "10.0")),
        slippage_bps=float(os.getenv("SLIPPAGE_BPS", "5.0")),
        algo_live_trading=os.getenv("ALGO_LIVE_TRADING", "false").lower() in {"1", "true", "yes"},
        algo_max_order_value_inr=float(os.getenv("ALGO_MAX_ORDER_VALUE_INR", "100000.0")),
        enable_crypto_ws=os.getenv("ENABLE_CRYPTO_WS", "true").lower() in {"1", "true", "yes"},
        crypto_ws_symbols=tuple(
            s.strip() for s in os.getenv("CRYPTO_WS_SYMBOLS", "BTC-USD,ETH-USD,SOL-USD").split(",") if s.strip()
        ),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_fast_model=os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b"),
        groq_reasoning_model=os.getenv("GROQ_REASONING_MODEL", "openai/gpt-oss-120b"),
        groq_timeout_sec=float(os.getenv("GROQ_TIMEOUT_SEC", "5.0")),
        groq_ttl_hours=float(os.getenv("GROQ_TTL_HOURS", "4.0")),
        enable_groq_sidecar=os.getenv("ENABLE_GROQ_SIDECAR", "true").lower() in {"1", "true", "yes"},
        usd_inr_rate=_positive_float(os.getenv("USD_INR_RATE"), default=85.0),
        auth_mode=_auth_mode(os.getenv("ENGINE_AUTH_MODE")),
    )


AUTH_MODES = ("strict", "prototype")


def _auth_mode(raw: str | None) -> str:
    """Parse ENGINE_AUTH_MODE, defaulting to strict and refusing unknown values instead of guessing."""
    value = (raw or "strict").strip().lower()
    if value not in AUTH_MODES:
        raise ValueError(f"ENGINE_AUTH_MODE must be one of {AUTH_MODES}, got {raw!r}")
    return value


def _positive_float(raw: str | None, default: float) -> float:
    """Parse a strictly positive float env value, using `default` when unset and failing fast when invalid."""
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Expected a positive number, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"Expected a positive number, got {raw!r}")
    return value

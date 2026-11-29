"""Shared state contract for the EngineService capability mixins."""

from __future__ import annotations

import threading

from app.config import Settings
from app.data.market_feed import MarketFeedRouter
from app.data.upstox_feed import UpstoxTickAggregator
from app.models.auto_corrector import AutoCorrector
from app.models.llm_worker import GroqRegimeSidecar
from app.models.timesfm_forecaster import TimesFMForecaster
from app.storage import StorageManager


class EngineState:
    """Attributes `EngineService.__init__` sets; declared here so each mixin documents what it relies on.

    Mixins also call each other's methods through `self` (e.g. forecasting -> core `_ensure_bars`); the
    concrete composition lives in `app.service.EngineService`.
    """

    settings: Settings
    storage: StorageManager
    feed_router: MarketFeedRouter
    tick_aggregator: UpstoxTickAggregator
    auto_corrector: AutoCorrector
    llm_sidecar: GroqRegimeSidecar
    timesfm: TimesFMForecaster
    _last_tick_reconcile_ts: float
    _flush_lock: threading.Lock

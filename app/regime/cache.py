"""In-process cache of regime history, keyed by (database, stress policy) and invalidated by the
store's data version.

Loading the 10-year, 500-symbol panel dominates request cost (seconds), and the answer only
changes when the daily refresh writes new rows. One lock serialises computation, so a burst of
cold requests does the work once instead of once per request.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from app.regime.state import HistorySnapshot, build_snapshot
from app.regime.store import UniverseStore


@dataclass(frozen=True)
class _Entry:
    version: int
    snapshot: HistorySnapshot


class RegimeHistoryCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], _Entry] = {}

    def get(self, store: UniverseStore, stress_policy: str) -> HistorySnapshot:
        key = (str(store.db_path.resolve()), stress_policy)
        with self._lock:
            # Read the version BEFORE loading: a write landing mid-load then leaves the entry tagged
            # with the older version, which forces one extra rebuild instead of serving stale data.
            version = store.data_version()
            entry = self._entries.get(key)
            if entry is not None and entry.version == version:
                return entry.snapshot
            snapshot = build_snapshot(store.load_panel(), stress_policy)
            self._entries[key] = _Entry(version, snapshot)
            return snapshot


REGIME_HISTORY_CACHE = RegimeHistoryCache()

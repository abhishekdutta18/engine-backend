"""Current regime state for the API: the last row of the causal history, plus optional live
option-chain / futures inputs that override the VIX-based VTS for today only.

Split in two so the expensive part can be cached: `build_snapshot` (load-dependent, computed
once per data version) and `state_from_snapshot` (per request: chain inputs and freshness).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from app.regime.config import (
    DEFAULT_STRESS_POLICY,
    MARKET_TIMEZONE,
    MIN_DAYS,
    MIN_SYMBOLS,
    STALE_AFTER_BUSINESS_DAYS,
)
from app.regime.history import classify_row, index_series, regime_history
from app.regime.store import UniversePanel
from app.regime.term import roll_yield, vol_term_structure


@dataclass(frozen=True)
class TermInputs:
    """Optional chain / futures inputs; anything missing falls back to VIX or reports unknown."""

    iv_near: float | None = None
    iv_next: float | None = None
    iv_month_after: float | None = None
    dte_near: float | None = None
    f_near: float | None = None
    f_next: float | None = None
    days_between: float | None = None


@dataclass(frozen=True)
class HistorySnapshot:
    """Regime history for one data version and stress policy; `history` is None when coverage is too thin."""

    history: pd.DataFrame | None
    coverage: dict[str, Any]


def build_snapshot(panel: UniversePanel, stress_policy: str = DEFAULT_STRESS_POLICY) -> HistorySnapshot:
    n_days, n_symbols = panel.closes.shape
    coverage: dict[str, Any] = {"symbols": n_symbols, "days": n_days, "min_symbols": MIN_SYMBOLS,
                                "min_days": MIN_DAYS}
    if n_symbols < MIN_SYMBOLS or n_days < MIN_DAYS:
        return HistorySnapshot(None, coverage)
    hist = regime_history(panel, stress_policy)
    if hist.empty or pd.isna(hist["z"].iloc[-1]):
        return HistorySnapshot(None, coverage)
    _, index_source = index_series(panel)
    return HistorySnapshot(hist, {**coverage, "index_source": index_source})


def _term_state(last: pd.Series, term: TermInputs) -> dict[str, Any]:
    chain = vol_term_structure(term.iv_near, term.iv_next, term.dte_near, term.iv_month_after)
    if chain.value is not None:
        vts, source = chain.value, chain.source
    elif pd.notna(last["vts"]):
        vts, source = float(last["vts"]), "vix"
    else:
        vts, source = None, "unknown"
    ry = None
    if term.f_near and term.f_next and term.days_between:
        ry = roll_yield(term.f_near, term.f_next, term.days_between)
    return {"roll_yield": ry, "vts": vts, "vts_source": source}


def _freshness(as_of: pd.Timestamp, today: date) -> dict[str, int]:
    """Business days between the last stored session and today (exchange holidays count as days)."""
    age = max(len(pd.bdate_range(as_of.normalize(), pd.Timestamp(today))) - 1, 0)
    return {"age_business_days": age, "stale_after_business_days": STALE_AFTER_BUSINESS_DAYS}


def state_from_snapshot(snapshot: HistorySnapshot, term: TermInputs = TermInputs(),
                        stress_policy: str = DEFAULT_STRESS_POLICY, today: date | None = None) -> dict[str, Any]:
    """Latest regime call; status is "stale" (data still returned) when the history has stopped updating."""
    if snapshot.history is None:
        return {"status": "insufficient_data", "coverage": snapshot.coverage}
    hist = snapshot.history
    last = hist.iloc[-1]
    term_state = _term_state(last, term)
    name, corridor, reasons = classify_row(last, term_state["vts"], stress_policy)
    freshness = _freshness(hist.index[-1], today or datetime.now(ZoneInfo(MARKET_TIMEZONE)).date())
    stale = freshness["age_business_days"] > STALE_AFTER_BUSINESS_DAYS
    return {
        "status": "stale" if stale else "ok",
        "as_of": hist.index[-1].strftime("%Y-%m-%d"),
        "freshness": freshness,
        "breadth": {k: float(last[k]) for k in ("participation", "log_trin", "dispersion", "avg_corr", "breadth")},
        "persistence": {"vr": float(last["vr"]), "z": float(last["z"]), "raw_state": last["raw_state"],
                        "state": last["state"]},
        "term_structure": term_state,
        "flags": {k: bool(last[k]) for k in ("rho_low", "rho_high", "dispersion_high", "index_trend_up")},
        "regime": {"name": name, "corridor": list(corridor), "reasons": list(reasons), "stress_policy": stress_policy},
        "coverage": snapshot.coverage,
    }


def regime_state(panel: UniversePanel, term: TermInputs = TermInputs(),
                 stress_policy: str = DEFAULT_STRESS_POLICY, today: date | None = None) -> dict[str, Any]:
    """Uncached convenience: build the snapshot and read the state from it."""
    return state_from_snapshot(build_snapshot(panel, stress_policy), term, stress_policy, today)

"""Current regime state for the API: the last row of the causal history, plus optional live
option-chain / futures inputs that override the VIX-based VTS for today only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from app.regime.config import DEFAULT_STRESS_POLICY, MIN_DAYS, MIN_SYMBOLS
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


def regime_state(panel: UniversePanel, term: TermInputs = TermInputs(),
                 stress_policy: str = DEFAULT_STRESS_POLICY) -> dict[str, Any]:
    """Latest breadth, persistence, term structure and regime call, or an insufficient-data report."""
    n_days, n_symbols = panel.closes.shape
    coverage = {"symbols": n_symbols, "days": n_days, "min_symbols": MIN_SYMBOLS, "min_days": MIN_DAYS}
    if n_symbols < MIN_SYMBOLS or n_days < MIN_DAYS:
        return {"status": "insufficient_data", "coverage": coverage}

    hist = regime_history(panel, stress_policy)
    if hist.empty or pd.isna(hist["z"].iloc[-1]):
        return {"status": "insufficient_data", "coverage": coverage}
    last = hist.iloc[-1]
    term_state = _term_state(last, term)
    name, corridor, reasons = classify_row(last, term_state["vts"], stress_policy)
    _, index_source = index_series(panel)
    return {
        "status": "ok",
        "as_of": hist.index[-1].strftime("%Y-%m-%d"),
        "breadth": {k: float(last[k]) for k in ("participation", "log_trin", "dispersion", "avg_corr", "breadth")},
        "persistence": {"vr": float(last["vr"]), "z": float(last["z"]), "raw_state": last["raw_state"],
                        "state": last["state"]},
        "term_structure": term_state,
        "flags": {k: bool(last[k]) for k in ("rho_low", "rho_high", "dispersion_high", "index_trend_up")},
        "regime": {"name": name, "corridor": list(corridor), "reasons": list(reasons), "stress_policy": stress_policy},
        "coverage": {**coverage, "index_source": index_source},
    }

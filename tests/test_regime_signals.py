"""Phase 2 regime signals: breadth (Tier A), variance-ratio persistence, term structure, regime map."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.regime.breadth import (
    avg_correlation,
    breadth_frame,
    dispersion,
    log_trin,
    participation,
)
from app.regime.persistence import (
    MEAN_REVERT,
    TREND,
    UNDETERMINED,
    apply_hysteresis,
    classify_persistence,
    variance_ratio,
)
from app.regime.regime import classify_regime
from app.regime.store import INDEX_SYMBOL, UniverseStore
from app.regime.term import roll_yield, vol_term_structure
from tests.test_api_endpoints import _build_test_client

DATES = pd.bdate_range("2024-01-01", periods=400)


def _panel(n_symbols: int = 40, n_days: int = 400, rho: float = 0.3, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.01, n_days)
    idio = rng.normal(0, 0.015, (n_days, n_symbols))
    rets = np.sqrt(rho) * common[:, None] + np.sqrt(1 - rho) * idio
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=DATES[:n_days],
                          columns=[f"S{i}" for i in range(n_symbols)])
    volumes = pd.DataFrame(rng.uniform(1e5, 2e5, (n_days, n_symbols)), index=closes.index, columns=closes.columns)
    return closes, volumes


def _ar1(phi: float, n: int = 1500, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.01, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return r


# --- breadth (spec 1.1) ------------------------------------------------------------------------

def test_participation_counts_only_symbols_with_data() -> None:
    closes = pd.DataFrame({"A": np.linspace(1, 100, 80), "B": np.linspace(100, 1, 80), "C": np.nan}, index=DATES[:80])
    assert participation(closes, span=20).iloc[-1] == pytest.approx(0.5)


def test_log_trin_is_zero_when_volume_matches_counts_and_positive_on_volume_thrust() -> None:
    closes = pd.DataFrame({"A": [10, 11], "B": [10, 9]}, index=DATES[:2], dtype=float)
    even = pd.DataFrame({"A": [1, 100], "B": [1, 100]}, index=DATES[:2], dtype=float)
    thrust = pd.DataFrame({"A": [1, 300], "B": [1, 100]}, index=DATES[:2], dtype=float)
    assert log_trin(closes, even).iloc[-1] == pytest.approx(0.0)
    assert log_trin(closes, thrust).iloc[-1] > 0


def test_log_trin_guards_against_no_decliners() -> None:
    closes = pd.DataFrame({"A": [10, 11], "B": [10, 12]}, index=DATES[:2], dtype=float)
    vols = pd.DataFrame({"A": [1, 100], "B": [1, 100]}, index=DATES[:2], dtype=float)
    assert np.isfinite(log_trin(closes, vols).iloc[-1])


def test_dispersion_is_cross_sectional_std() -> None:
    rets = pd.DataFrame({"A": [0.01], "B": [-0.01], "C": [0.0]}, index=DATES[:1])
    assert dispersion(rets).iloc[0] == pytest.approx(np.std([0.01, -0.01, 0.0]))


def test_avg_correlation_matches_pairwise_mean() -> None:
    closes, _ = _panel(rho=0.35)
    rets = np.log(closes).diff().dropna()
    est = avg_correlation(rets, window=250).iloc[-1]
    window = rets.iloc[-250:]
    pairwise = window.corr().values[np.triu_indices(window.shape[1], 1)].mean()
    assert est == pytest.approx(pairwise, abs=0.02)


def test_breadth_frame_is_bounded_and_has_all_components() -> None:
    closes, volumes = _panel()
    frame = breadth_frame(closes, volumes)
    assert {"participation", "log_trin", "dispersion", "avg_corr", "breadth"} <= set(frame.columns)
    b = frame["breadth"].dropna()
    assert len(b) > 100 and b.between(-1, 1).all()


def test_breadth_rises_when_the_whole_universe_rallies() -> None:
    closes, volumes = _panel()
    rng = np.random.default_rng(9)
    drift = 0.004 + rng.normal(0, 0.01, (30, closes.shape[1]))  # broad advance, stock-specific noise
    rally = closes.copy()
    rally.iloc[-30:] = closes.iloc[-31].values * np.exp(np.cumsum(drift, axis=0))
    assert breadth_frame(rally, volumes)["breadth"].iloc[-1] > breadth_frame(closes, volumes)["breadth"].iloc[-1]


# --- persistence (spec 1.2) --------------------------------------------------------------------

def test_variance_ratio_detects_trend_and_mean_reversion() -> None:
    _, z_trend = variance_ratio(_ar1(0.3), q=5)
    _, z_mr = variance_ratio(_ar1(-0.3), q=5)
    _, z_rw = variance_ratio(_ar1(0.0), q=5)
    assert z_trend > 1.96 and z_mr < -1.96 and abs(z_rw) < 1.96


def test_variance_ratio_rejects_short_series() -> None:
    with pytest.raises(ValueError):
        variance_ratio(np.zeros(8), q=5)


def test_classify_persistence_gates_at_95pct() -> None:
    assert classify_persistence(2.5) == TREND
    assert classify_persistence(-2.5) == MEAN_REVERT
    assert classify_persistence(1.0) == UNDETERMINED
    assert classify_persistence(float("nan")) == UNDETERMINED


def test_hysteresis_needs_k_consecutive_sessions() -> None:
    raw = [TREND, TREND, TREND, MEAN_REVERT, MEAN_REVERT, TREND, MEAN_REVERT, MEAN_REVERT, MEAN_REVERT]
    assert apply_hysteresis(raw, k=3) == [
        UNDETERMINED, UNDETERMINED, TREND, TREND, TREND, TREND, TREND, TREND, MEAN_REVERT]


# --- term structure (spec 1.3) -----------------------------------------------------------------

def test_roll_yield_annualises_the_calendar_spread() -> None:
    assert roll_yield(f_near=22000, f_next=22110, days_between=30) == pytest.approx(110 / 22000 * 365 / 30)


def test_roll_yield_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        roll_yield(f_near=0, f_next=1, days_between=30)


def test_vts_uses_next_vs_month_after_near_expiry() -> None:
    normal = vol_term_structure(iv_near=0.12, iv_next=0.13, dte_near=10)
    near_expiry = vol_term_structure(iv_near=0.30, iv_next=0.13, dte_near=1, iv_month_after=0.14)
    assert normal.value == pytest.approx(0.13 / 0.12 - 1) and normal.source == "chain"
    assert near_expiry.value == pytest.approx(0.14 / 0.13 - 1) and near_expiry.source == "chain_next"


def test_vts_falls_back_to_vix_then_unknown() -> None:
    vix = vol_term_structure(vix=20.0, vix_mean=16.0)
    assert vix.value == pytest.approx(16.0 / 20.0 - 1) and vix.source == "vix"
    assert vol_term_structure().value is None


# --- regime map (spec 4) -----------------------------------------------------------------------

def test_regime_map_matches_spec_table() -> None:
    stress = classify_regime(breadth=-0.6, persistence=UNDETERMINED, vts=-0.05, rho_high=True,
                             rho_low=False, dispersion_high=False, index_trend_up=False)
    bull = classify_regime(breadth=0.5, persistence=TREND, vts=0.04, rho_high=False,
                           rho_low=True, dispersion_high=False, index_trend_up=True)
    narrow = classify_regime(breadth=-0.2, persistence=UNDETERMINED, vts=0.02, rho_high=False,
                             rho_low=True, dispersion_high=False, index_trend_up=True)
    sideways = classify_regime(breadth=0.1, persistence=MEAN_REVERT, vts=0.02, rho_high=False,
                               rho_low=False, dispersion_high=True, index_trend_up=False)
    assert (stress.name, stress.corridor) == ("breadth_collapse", (-0.30, 0.10))
    assert (bull.name, bull.corridor) == ("broad_bull", (0.85, 1.15))
    assert (narrow.name, narrow.corridor) == ("narrow_rally", (0.60, 0.85))
    assert (sideways.name, sideways.corridor) == ("sideways_dispersion", (-0.10, 0.25))


def test_unknown_vts_never_confirms_bull_or_stress() -> None:
    call = classify_regime(breadth=0.5, persistence=TREND, vts=None, rho_high=False,
                           rho_low=True, dispersion_high=False, index_trend_up=True)
    assert (call.name, call.corridor) == ("undetermined", (0.40, 0.80))


# --- universe store ----------------------------------------------------------------------------

def _seed_store(store: UniverseStore, closes: pd.DataFrame, volumes: pd.DataFrame) -> None:
    long = closes.stack().rename("close").to_frame().join(volumes.stack().rename("volume"))
    long.index.names = ["ts", "symbol"]
    store.upsert_eod(long.reset_index())
    idx = closes.mean(axis=1).rename("close").to_frame().assign(volume=0.0, symbol=INDEX_SYMBOL)
    idx.index.name = "ts"
    store.upsert_eod(idx.reset_index())


def test_store_round_trip_keeps_index_separate_and_skips_feed_buffer(tmp_path: Path) -> None:
    db = tmp_path / "u.db"
    store = UniverseStore(db)
    closes, volumes = _panel(n_symbols=5, n_days=30)
    _seed_store(store, closes, volumes)
    panel = store.load_panel()
    assert panel.closes.shape == (30, 5) and INDEX_SYMBOL not in panel.closes.columns
    assert len(panel.index_close) == 30
    with sqlite3.connect(db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "feed_buffer" not in tables


def test_store_rejects_bad_rows(tmp_path: Path) -> None:
    store = UniverseStore(tmp_path / "u.db")
    with pytest.raises(ValueError):
        store.upsert_eod(pd.DataFrame({"ts": ["2024-01-01"], "symbol": ["X"], "close": [-1.0], "volume": [1.0]}))


# --- endpoint ----------------------------------------------------------------------------------

def test_regime_state_endpoint_reports_insufficient_data_when_empty(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    body = client.get("/regime/state").json()
    assert body["status"] == "insufficient_data"


def test_regime_state_endpoint_returns_full_state(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    closes, volumes = _panel(n_symbols=40, n_days=400)
    _seed_store(UniverseStore(tmp_path / "test_engine.db"), closes, volumes)
    resp = client.get("/regime/state", params={"iv_near": 0.12, "iv_next": 0.13, "dte_near": 10,
                                               "f_near": 22000, "f_next": 22100, "days_between": 28})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "stale"  # synthetic history ends in 2025: still reported, but flagged
    assert body["freshness"]["age_business_days"] > body["freshness"]["stale_after_business_days"]
    assert {"breadth", "persistence", "term_structure", "regime", "coverage"} <= body.keys()
    assert -1 <= body["breadth"]["breadth"] <= 1
    assert body["regime"]["corridor"][0] < body["regime"]["corridor"][1]
    assert body["coverage"]["symbols"] == 40


def test_stress_needs_correlation_high_relative_to_its_own_history():
    # NIFTY 500 average pairwise correlation rarely exceeds 0.4, so an absolute 0.6 gate never fires.
    calm = classify_regime(breadth=-0.6, persistence=UNDETERMINED, vts=-0.05, rho_high=False,
                           rho_low=False, dispersion_high=False, index_trend_up=False)
    stressed = classify_regime(breadth=-0.6, persistence=UNDETERMINED, vts=-0.05, rho_high=True,
                               rho_low=False, dispersion_high=False, index_trend_up=False)
    assert calm.name == "undetermined"
    assert stressed.name == "breadth_collapse"


def test_rho_high_flag_is_a_trailing_percentile_not_an_absolute_level():
    from app.regime.history import flag_series

    idx = pd.date_range("2024-01-01", periods=400, freq="B")
    corr = pd.Series(0.20, index=idx)
    corr.iloc[-5:] = 0.35  # well below 0.6, but a spike for this universe
    frame = pd.DataFrame({"avg_corr": corr, "dispersion": 0.02}, index=idx)
    flags = flag_series(frame, pd.Series(100.0, index=idx))
    assert bool(flags["rho_high"].iloc[-1])
    assert not bool(flags["rho_high"].iloc[-10])


def _history_panel(n_days: int = 400):
    from app.regime.store import UniversePanel

    closes, volumes = _panel(n_symbols=30, n_days=n_days, seed=7)
    index = closes.mean(axis=1)
    vix = pd.Series(15.0, index=closes.index) + np.random.default_rng(2).normal(0, 1, n_days)
    return UniversePanel(closes, volumes, index, vix)


def test_regime_history_rows_do_not_change_when_future_data_arrives():
    # No look-ahead: what the backtest reports for day t must be what the live call said on day t.
    from app.regime.history import regime_history
    from app.regime.store import UniversePanel

    full = _history_panel()
    cut = 360
    early = UniversePanel(full.closes.iloc[:cut], full.volumes.iloc[:cut], full.index_close.iloc[:cut],
                          full.vix.iloc[:cut])
    h_full, h_early = regime_history(full), regime_history(early)
    common = h_early.index
    cols = ["breadth", "z", "state", "vts", "rho_low", "rho_high", "regime"]
    pd.testing.assert_frame_equal(h_full.loc[common, cols], h_early[cols], check_exact=False, rtol=1e-9)


def test_forward_returns_align_to_the_decision_date():
    from app.regime.backtest import forward_returns

    px = pd.Series([100.0, 110.0, 121.0, 133.1])
    fwd = forward_returns(px, 1)
    assert fwd.iloc[0] == pytest.approx(np.log(1.1))
    assert np.isnan(fwd.iloc[-1])
    with pytest.raises(ValueError):
        forward_returns(px, 0)


def test_evaluate_regimes_groups_forward_returns_by_regime():
    from app.regime.backtest import evaluate_regimes

    idx = pd.date_range("2024-01-01", periods=6, freq="B")
    hist = pd.DataFrame({"index_close": [100, 101, 99, 102, 103, 104.0],
                         "regime": ["a", "b", "a", "b", "a", "b"]}, index=idx)
    out = evaluate_regimes(hist, horizon=1)
    assert out.loc["ALL", "days"] == 5  # last row has no forward return
    assert out.loc["a", "days"] == 3 and out.loc["b", "days"] == 2
    assert out.loc["a", "mean_fwd"] == pytest.approx(np.mean([np.log(1.01), np.log(102 / 99), np.log(104 / 103)]))


STRESS_ROW = {"breadth": -0.6, "persistence": UNDETERMINED, "vts": -0.05, "rho_high": True, "rho_low": False,
                  "dispersion_high": False}


@pytest.mark.parametrize(
    ("policy", "index_trend_up", "name", "corridor"),
    [
        ("spec", True, "breadth_collapse", (-0.30, 0.10)),
        ("spec", False, "breadth_collapse", (-0.30, 0.10)),
        ("trim", True, "breadth_collapse", (0.20, 0.60)),
        ("trim", False, "breadth_collapse", (0.20, 0.60)),
        # trend_gated: a breadth collapse while the index is still above trend is a dip, not a crash
        ("trend_gated", True, "stress_warning", (0.40, 0.80)),
        ("trend_gated", False, "breadth_collapse", (-0.30, 0.10)),
    ],
)
def test_stress_policy_gate_selects_the_collapse_corridor(policy, index_trend_up, name, corridor):
    call = classify_regime(**STRESS_ROW, index_trend_up=index_trend_up, stress_policy=policy)
    assert call.name == name
    assert call.corridor == pytest.approx(corridor)


def test_default_stress_policy_is_trend_gated():
    call = classify_regime(**STRESS_ROW, index_trend_up=True)
    assert call.name == "stress_warning"


def test_unknown_stress_policy_is_rejected():
    with pytest.raises(ValueError, match="stress_policy"):
        classify_regime(**STRESS_ROW, index_trend_up=True, stress_policy="yolo")


def test_regime_state_endpoint_validates_stress_policy(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    assert client.get("/regime/state", params={"stress_policy": "yolo"}).status_code == 422
    assert client.get("/regime/state", params={"stress_policy": "spec"}).status_code == 200



# --- cache and freshness ------------------------------------------------------------------------

def _seeded_store(tmp_path: Path) -> UniverseStore:
    store = UniverseStore(tmp_path / "u.db")
    closes, volumes = _panel(n_symbols=30, n_days=400)
    _seed_store(store, closes, volumes)
    return store


def test_data_version_moves_only_when_rows_are_written(tmp_path: Path) -> None:
    store = UniverseStore(tmp_path / "u.db")
    v0 = store.data_version()
    assert store.data_version() == v0
    store.upsert_eod(pd.DataFrame({"ts": ["2024-01-01"], "symbol": ["X"], "close": [1.0], "volume": [1.0]}))
    assert store.data_version() > v0


def test_history_cache_reloads_only_after_new_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.regime.cache import RegimeHistoryCache

    store = _seeded_store(tmp_path)
    loads = []
    original = UniverseStore.load_panel
    monkeypatch.setattr(UniverseStore, "load_panel", lambda self, *a, **k: loads.append(1) or original(self, *a, **k))
    cache = RegimeHistoryCache()
    first = cache.get(store, "trend_gated")
    assert cache.get(store, "trend_gated") is first
    assert len(loads) == 1
    store.upsert_eod(pd.DataFrame({"ts": ["2030-01-01"], "symbol": ["S0"], "close": [100.0], "volume": [1.0]}))
    assert cache.get(store, "trend_gated") is not first
    assert len(loads) == 2


def test_history_cache_computes_once_under_concurrent_cold_requests(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from app.regime.cache import RegimeHistoryCache

    store = _seeded_store(tmp_path)
    loads = []
    original = UniverseStore.load_panel
    monkeypatch.setattr(UniverseStore, "load_panel", lambda self, *a, **k: loads.append(1) or original(self, *a, **k))
    cache = RegimeHistoryCache()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: cache.get(store, "spec"), range(8)))
    assert len(loads) == 1
    assert all(r is results[0] for r in results)


def test_regime_state_flags_stale_history() -> None:
    from app.regime.state import regime_state

    panel = _history_panel()
    as_of = panel.closes.index[-1].date()
    fresh = regime_state(panel, today=as_of)
    stale = regime_state(panel, today=(pd.Timestamp(as_of) + pd.offsets.BDay(5)).date())
    assert fresh["status"] == "ok" and fresh["freshness"]["age_business_days"] == 0
    assert stale["status"] == "stale" and stale["freshness"]["age_business_days"] == 5
    assert stale["regime"] == fresh["regime"]  # stale data is still reported, only flagged

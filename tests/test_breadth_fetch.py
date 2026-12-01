"""Daily breadth refresh: constituent-list fallback and the coverage gate that fails the timer run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_breadth_history", Path(__file__).resolve().parent.parent / "scripts" / "fetch_breadth_history.py"
)
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)

CSV = "Company Name,Industry,Symbol,Series,ISIN Code\nACC Ltd.,Construction,ACC,EQ,INE012A01025\n"


def test_successful_download_refreshes_the_cached_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "n500.csv"
    monkeypatch.setattr(fetch, "_download_text", lambda url: CSV)
    mapping = fetch.resolve_constituents("https://example.invalid/list.csv", cache)
    assert mapping == {"ACC.NS": "NSE_EQ|INE012A01025"}
    assert cache.read_text() == CSV


def test_failed_download_falls_back_to_the_cached_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "n500.csv"
    cache.write_text(CSV)

    def blocked(url: str) -> str:
        raise OSError("HTTP 403")

    monkeypatch.setattr(fetch, "_download_text", blocked)
    assert fetch.resolve_constituents("https://example.invalid/list.csv", cache) == {"ACC.NS": "NSE_EQ|INE012A01025"}


def test_failed_download_without_a_cache_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(url: str) -> str:
        raise OSError("HTTP 403")

    monkeypatch.setattr(fetch, "_download_text", blocked)
    with pytest.raises(OSError):
        fetch.resolve_constituents("https://example.invalid/list.csv", tmp_path / "missing.csv")


def test_coverage_gate() -> None:
    assert fetch.coverage_problems(with_data=480, total=503, missing=["BAGMANE.NS"]) == []
    assert "coverage" in fetch.coverage_problems(with_data=300, total=503, missing=[])[0]
    assert "^NSEI" in fetch.coverage_problems(with_data=500, total=503, missing=["^NSEI"])[0]

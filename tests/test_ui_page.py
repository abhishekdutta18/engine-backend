"""Regression tests for the /ui page: route methods and chart wiring in static/index.html."""

from pathlib import Path

from tests.test_api_endpoints import _build_test_client

INDEX_HTML = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")


def test_ui_answers_head_requests_for_uptime_probes(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.head("/ui")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")


def test_chart_css_is_called_not_stringified() -> None:
    # chartCss is a function; assigning it directly injects its source text, not CSS.
    assert "textContent = mod.chartCss;" not in INDEX_HTML
    assert "mod.chartCss()" in INDEX_HTML


def test_chart_enhancements_are_installed() -> None:
    assert "mod.enhanceCharts(document)" in INDEX_HTML


def test_line_charts_are_not_stretched_non_uniformly() -> None:
    # preserveAspectRatio="none" squashes axis text and turns markers into ellipses.
    assert 'preserveAspectRatio="none"' not in INDEX_HTML

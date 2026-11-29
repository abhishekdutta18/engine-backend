"""Tests for tick-level aggregation, ring buffer, and /ticks endpoints."""

from __future__ import annotations

from pathlib import Path

from app.data.crypto_feed import parse_coinbase_ticker
from app.data.upstox_feed import UpstoxTickAggregator
from tests.test_api_endpoints import _build_test_client


def test_coinbase_crypto_ticker_parser_and_aggregator() -> None:
    raw = '{"type":"ticker","product_id":"BTC-USD","price":"59111.82","last_size":"0.05","volume_24h":"4418.9","open_24h":"58500.0"}'
    feeds = parse_coinbase_ticker(raw)
    assert "BTC-USD" in feeds
    agg = UpstoxTickAggregator()
    bars = agg.ingest_feeds(feeds, ts_date="2026-11-29")
    assert float(bars["BTC-USD"]["close"].iloc[0]) == 59111.82
    ticks = agg.get_ticks("BTC-USD", limit=5)["BTC-USD"]
    assert ticks[0]["ltp"] == 59111.82
    assert ticks[0]["ltq"] == 0.05


def test_tick_aggregator_ltq_accumulation_and_ring_buffer() -> None:
    agg = UpstoxTickAggregator(max_ticks_per_symbol=5)
    agg.ingest_feeds({"NSE_EQ|TEST": {"ltpc": {"ltp": 100.0, "ltq": 10}}}, ts_date="2026-11-28")
    bars = agg.ingest_feeds({"NSE_EQ|TEST": {"ltpc": {"ltp": 102.5, "ltq": 15}}}, ts_date="2026-11-28")
    df = bars["NSE_EQ|TEST"]
    assert float(df["open"].iloc[0]) == 100.0
    assert float(df["high"].iloc[0]) == 102.5
    assert float(df["close"].iloc[0]) == 102.5
    assert float(df["volume"].iloc[0]) == 25.0

    ticks = agg.get_ticks("NSE_EQ|TEST", limit=10)["NSE_EQ|TEST"]
    assert len(ticks) == 2
    assert ticks[0]["ltp"] == 102.5
    assert ticks[1]["ltp"] == 100.0


def test_ticks_ingest_and_query_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    ing = client.post(
        "/ticks/ingest",
        json={"feeds": {"NSE_EQ|INE002A01018": {"ltpc": {"ltp": 1385.5, "ltq": 50}, "vtt": 120000}}},
    )
    assert ing.status_code == 200
    assert ing.json()["upserted"]["NSE_EQ|INE002A01018"] == 1

    res = client.get("/ticks", params={"symbol": "NSE_EQ|INE002A01018", "limit": 5})
    assert res.status_code == 200
    ticks = res.json()["ticks"]["NSE_EQ|INE002A01018"]
    assert len(ticks) == 1
    assert ticks[0]["ltp"] == 1385.5
    assert ticks[0]["ltq"] == 50.0

"""24/7 Crypto tick-level WebSocket feed client (Coinbase Exchange public ticker)."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable

import requests
import websockets

logger = logging.getLogger(__name__)

COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"


def parse_coinbase_ticker(raw: bytes | str) -> dict[str, dict[str, Any]]:
    """Convert a Coinbase Exchange WebSocket ticker frame into {symbol: feed_entry}."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    msg = json.loads(text)
    if msg.get("type") != "ticker":
        return {}
    sym = msg.get("product_id")
    price = msg.get("price")
    if not sym or price is None:
        return {}
    try:
        ltp = float(price)
        if ltp <= 0:
            return {}
        ltq = float(msg.get("last_size") or 0.0)
        vtt = float(msg.get("volume_24h") or 0.0)
        cp = float(msg.get("open_24h") or 0.0)
    except (TypeError, ValueError):
        return {}
    return {
        str(sym): {
            "ltpc": {"ltp": ltp, "ltq": ltq, "cp": cp},
            "vtt": vtt,
        }
    }


async def stream_coinbase_ticks(
    product_ids: list[str],
    on_feeds: Callable[[dict[str, Any]], Awaitable[None]],
    stop_event: asyncio.Event,
) -> None:
    """Connect to Coinbase Exchange WebSocket and stream 24/7 crypto ticks with auto-reconnect."""
    if not product_ids:
        return
    sub_msg = json.dumps({"type": "subscribe", "product_ids": product_ids, "channels": ["ticker"]})
    while not stop_event.is_set():
        try:
            async with websockets.connect(COINBASE_WS_URL, open_timeout=10, ping_interval=20) as ws:
                await ws.send(sub_msg)
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        feeds = parse_coinbase_ticker(raw)
                        if feeds:
                            await on_feeds(feeds)
                    except asyncio.TimeoutError:
                        continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Coinbase WebSocket stream interrupted: %s", exc)
            await asyncio.sleep(3.0)


def fetch_deribit_atm_option(currency: str = "BTC", bias: str = "CE", timeout: float = 10.0) -> dict[str, Any] | None:
    """Fetch nearest-to-ATM 24/7 live crypto option from Deribit public API."""
    curr = currency.split("-")[0].upper()
    if curr not in ("BTC", "ETH"):
        curr = "BTC"
    opt_suffix = "-C" if bias.upper() in ("CE", "C", "CALL") else "-P"
    url = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
    resp = requests.get(url, params={"currency": curr, "kind": "option"}, timeout=timeout)
    resp.raise_for_status()
    rows = [
        r for r in (resp.json().get("result") or [])
        if str(r.get("instrument_name", "")).endswith(opt_suffix)
        and float(r.get("mark_price") or 0.0) > 0
        and float(r.get("underlying_price") or 0.0) > 0
    ]
    if not rows:
        return None

    def _strike(name: str) -> float:
        parts = name.split("-")
        return float(parts[2]) if len(parts) >= 4 else 0.0

    best = min(rows, key=lambda r: abs(_strike(r["instrument_name"]) - float(r["underlying_price"])))
    name = str(best["instrument_name"])
    parts = name.split("-")
    spot = float(best["underlying_price"])
    prem_usd = round(float(best["mark_price"]) * spot, 2)
    return {
        "instrument": name,
        "option_type": "CE" if opt_suffix == "-C" else "PE",
        "strike": _strike(name),
        "expiry": parts[1] if len(parts) >= 2 else "",
        "premium": prem_usd,
        "mark_iv": round(float(best.get("mark_iv") or 0.0), 2),
        "underlying_price": round(spot, 2),
        "open_interest": float(best.get("open_interest") or 0.0),
    }


def fetch_deribit_instrument_price(instrument_name: str, timeout: float = 5.0) -> float | None:
    """Fetch live 24/7 USD mark price for a specific Deribit option instrument."""
    url = "https://www.deribit.com/api/v2/public/ticker"
    resp = requests.get(url, params={"instrument_name": instrument_name}, timeout=timeout)
    resp.raise_for_status()
    res = resp.json().get("result") or {}
    mark = float(res.get("mark_price") or 0.0)
    spot = float(res.get("underlying_price") or 0.0)
    if mark > 0 and spot > 0:
        return round(mark * spot, 2)
    return None

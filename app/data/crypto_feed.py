"""24/7 Crypto tick-level WebSocket feed client (Coinbase Exchange public ticker)."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable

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

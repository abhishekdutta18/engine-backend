"""Upstox V3 REST (Historical Candles, Market Quotes) and WebSocket V3 feed client."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import requests

logger = logging.getLogger(__name__)

UPSTOX_V3_BASE = "https://api.upstox.com/v3"
UPSTOX_HFT_V3_BASE = "https://api-hft.upstox.com/v3"
WS_RECONNECT_BASE_SEC = 1.0
WS_RECONNECT_MAX_SEC = 60.0
WS_RECV_TIMEOUT_SEC = 5.0


class UpstoxFeedClient:
    """Server-side Upstox V3 REST & WebSocket market data client."""

    def __init__(self, access_token: str | None = None, timeout: float = 15.0) -> None:
        self.access_token = access_token
        self.timeout = timeout

    def _headers(self, require_auth: bool = False) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        elif require_auth:
            raise RuntimeError("UPSTOX_ACCESS_TOKEN is required for authenticated Upstox endpoints")
        return headers

    def inspect_token_status(self, warn_hours: float = 2.0) -> dict[str, Any]:
        """Decode Upstox JWT exp claim locally without exposing the raw token."""
        if not self.access_token:
            return {
                "configured": False,
                "expired": True,
                "expiring_soon": False,
                "expires_at_utc": None,
                "hours_remaining": 0.0,
            }
        parts = self.access_token.split(".")
        if len(parts) < 2:
            return {
                "configured": True,
                "expired": False,
                "expiring_soon": False,
                "expires_at_utc": None,
                "hours_remaining": None,
            }
        try:
            b64 = parts[1] + "=" * (-len(parts[1]) % 4)
            payload = json.loads(base64.urlsafe_b64decode(b64).decode("utf-8"))
            exp = payload.get("exp")
            if exp is None:
                return {
                    "configured": True,
                    "expired": False,
                    "expiring_soon": False,
                    "expires_at_utc": None,
                    "hours_remaining": None,
                }
            exp_ts = float(exp)
            now_ts = time.time()
            rem_sec = exp_ts - now_ts
            rem_hrs = round(rem_sec / 3600.0, 2)
            exp_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat()
            return {
                "configured": True,
                "expired": rem_sec <= 0,
                "expiring_soon": 0 < rem_sec <= warn_hours * 3600.0,
                "expires_at_utc": exp_iso,
                "hours_remaining": rem_hrs,
            }
        except Exception:
            return {
                "configured": True,
                "expired": False,
                "expiring_soon": False,
                "expires_at_utc": None,
                "hours_remaining": None,
            }

    def fetch_historical_candles(
        self,
        instrument_key: str,
        unit: str = "days",
        interval: int = 1,
        to_date: str | None = None,
        from_date: str | None = None,
        lookback_days: int = 365,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV candles from Upstox V3 API."""
        end_dt = date.fromisoformat(to_date) if to_date else date.today()
        start_dt = date.fromisoformat(from_date) if from_date else (end_dt - timedelta(days=lookback_days))
        encoded_key = quote(instrument_key, safe="")
        url = (
            f"{UPSTOX_V3_BASE}/historical-candle/"
            f"{encoded_key}/{unit}/{interval}/{end_dt.isoformat()}/{start_dt.isoformat()}"
        )
        resp = requests.get(url, headers=self._headers(require_auth=False), timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        candles = payload.get("data", {}).get("candles", [])
        if not candles:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])

        rows = [
            {
                "ts": str(c[0])[:10] if unit == "days" else str(c[0]),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]) if len(c) > 5 else 0.0,
            }
            for c in candles
            if len(c) >= 5
        ]
        df = pd.DataFrame(rows)
        return df.sort_values("ts").reset_index(drop=True)

    def fetch_market_quote(self, instrument_keys: list[str]) -> dict[str, Any]:
        """Fetch live OHLC/LTP quotes from Upstox V3 Market Quote API."""
        url = f"{UPSTOX_V3_BASE}/market-quote/ohlc"
        params = {"instrument_key": ",".join(instrument_keys), "interval": "1d"}
        resp = requests.get(url, headers=self._headers(require_auth=True), params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", {})

    def fetch_funds_and_margin(self, segment: str | None = None) -> dict[str, Any]:
        """Fetch available funds and margin from Upstox V2."""
        url = "https://api.upstox.com/v2/user/get-funds-and-margin"
        params = {"segment": segment} if segment else None
        resp = requests.get(url, headers=self._headers(require_auth=True), params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", {})

    def fetch_positions(self) -> list[dict[str, Any]]:
        """Fetch short-term open positions from Upstox V2."""
        url = "https://api.upstox.com/v2/portfolio/short-term-positions"
        resp = requests.get(url, headers=self._headers(require_auth=True), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", []) or []

    def fetch_holdings(self) -> list[dict[str, Any]]:
        """Fetch long-term DEMAT holdings from Upstox V2."""
        url = "https://api.upstox.com/v2/portfolio/long-term-holdings"
        resp = requests.get(url, headers=self._headers(require_auth=True), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", []) or []

    def fetch_order_book(self) -> list[dict[str, Any]]:
        """Fetch today's order book from Upstox V2."""
        url = "https://api.upstox.com/v2/order/retrieve-all"
        resp = requests.get(url, headers=self._headers(require_auth=True), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", []) or []

    def place_order_v3(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Place an order via Upstox V3 HFT order endpoint."""
        url = f"{UPSTOX_HFT_V3_BASE}/order/place"
        resp = requests.post(url, headers=self._headers(require_auth=True), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def cancel_order_v3(self, order_id: str) -> dict[str, Any]:
        """Cancel an open/pending order via Upstox V3 HFT cancel endpoint."""
        url = f"{UPSTOX_HFT_V3_BASE}/order/cancel"
        resp = requests.delete(
            url, headers=self._headers(require_auth=True), params={"order_id": order_id}, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def fetch_option_expiries(self, instrument_key: str) -> list[str]:
        """Fetch sorted option expiry dates for an underlying from Upstox v2/option/contract."""
        url = "https://api.upstox.com/v2/option/contract"
        resp = requests.get(
            url, headers=self._headers(require_auth=True), params={"instrument_key": instrument_key}, timeout=self.timeout
        )
        resp.raise_for_status()
        contracts = resp.json().get("data", [])
        return sorted({str(c["expiry"]) for c in contracts if c.get("expiry")})

    def fetch_option_contracts(self, instrument_key: str, expiry_date: str | None = None) -> list[dict[str, Any]]:
        """Fetch option contract metadata (instrument_key, lot_size, strike, type) for an underlying."""
        url = "https://api.upstox.com/v2/option/contract"
        params = {"instrument_key": instrument_key}
        if expiry_date:
            params["expiry_date"] = expiry_date
        resp = requests.get(url, headers=self._headers(require_auth=True), params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("data", []) or []

    def fetch_option_lot_size(self, underlying_key: str, expiry_date: str, option_instrument_key: str) -> int | None:
        """Return the exchange lot size for one option contract, or None if it is not listed."""
        for contract in self.fetch_option_contracts(underlying_key, expiry_date or None):
            if contract.get("instrument_key") == option_instrument_key:
                lot = int(float(contract.get("lot_size") or 0))
                return lot if lot > 0 else None
        return None

    def fetch_option_chain(self, instrument_key: str, expiry_date: str) -> list[dict[str, Any]]:
        """Fetch live option chain (LTP, OI, IV, Greeks) for an underlying and expiry."""
        url = "https://api.upstox.com/v2/option/chain"
        resp = requests.get(
            url,
            headers=self._headers(require_auth=True),
            params={"instrument_key": instrument_key, "expiry_date": expiry_date},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def authorize_websocket(self) -> str:
        """Obtain an authorized WebSocket V3 feed URL from Upstox."""
        url = f"{UPSTOX_V3_BASE}/feed/market-data-feed/authorize"
        resp = requests.get(url, headers=self._headers(require_auth=True), timeout=self.timeout)
        resp.raise_for_status()
        ws_url = resp.json().get("data", {}).get("authorized_redirect_uri")
        if not ws_url:
            raise RuntimeError("Upstox authorize endpoint did not return authorized_redirect_uri")
        return ws_url

    async def stream_live_ticks(
        self,
        instrument_keys: list[str],
        on_message: Callable[[bytes | str], Awaitable[None]],
        mode: str = "full",
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Stream live ticks from Upstox WebSocket V3, reconnecting with capped exponential backoff."""
        import websockets  # local import so REST-only tests need no WS loop

        backoff = WS_RECONNECT_BASE_SEC
        while stop_event is None or not stop_event.is_set():
            try:
                # authorize_websocket is blocking HTTP; keep it off the event loop
                ws_url = await asyncio.to_thread(self.authorize_websocket)
                sub_payload = json.dumps(
                    {
                        "guid": str(uuid.uuid4()),
                        "method": "sub",
                        "data": {"mode": mode, "instrumentKeys": instrument_keys},
                    }
                ).encode("utf-8")
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(sub_payload)
                    backoff = WS_RECONNECT_BASE_SEC
                    while stop_event is None or not stop_event.is_set():
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=WS_RECV_TIMEOUT_SEC)
                        except asyncio.TimeoutError:
                            continue
                        await on_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Upstox WebSocket interrupted (%s); reconnecting in %.0fs", exc, backoff)
            if stop_event is not None and stop_event.is_set():
                break
            await _sleep_or_stop(backoff, stop_event)
            backoff = min(backoff * 2.0, WS_RECONNECT_MAX_SEC)


async def _sleep_or_stop(delay: float, stop_event: asyncio.Event | None) -> None:
    """Sleep for `delay` seconds, returning early if `stop_event` is set."""
    if stop_event is None:
        await asyncio.sleep(delay)
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=delay)
    except asyncio.TimeoutError:
        pass


def parse_upstox_tick_payload(raw: bytes | str) -> dict[str, dict[str, float]]:
    """Decode Upstox V3 WebSocket JSON or Protobuf binary tick message into {symbol: tick}."""
    if isinstance(raw, str):
        data = json.loads(raw)
        return data.get("feeds", {})

    # Try UTF-8 JSON first, then fall back to Upstox SDK Protobuf decoder
    try:
        data = json.loads(raw.decode("utf-8"))
        return data.get("feeds", {})
    except Exception:
        pass

    try:
        from google.protobuf.json_format import MessageToDict
        import upstox_client.feeder.proto.MarketDataFeedV3_pb2 as pb

        feed_resp = pb.FeedResponse()
        feed_resp.ParseFromString(raw)
        return MessageToDict(feed_resp).get("feeds", {})
    except Exception as exc:
        logger.debug("Unable to decode Upstox binary frame: %s", exc)
        return {}


class UpstoxTickAggregator:
    """Aggregates streaming Upstox ticks into daily OHLCV DataFrames and a per-symbol tick buffer."""

    def __init__(self, max_ticks_per_symbol: int = 500) -> None:
        self._bars: dict[tuple[str, str], dict[str, float]] = {}
        self._latest_day: dict[str, str] = {}
        self._ticks: dict[str, deque[dict[str, Any]]] = {}
        self._max_ticks = max_ticks_per_symbol
        self._ist = ZoneInfo("Asia/Kolkata")
        # Ticks arrive on the event loop while REST handlers read from the threadpool
        self._lock = threading.RLock()

    def _session_clock(self, symbol: str) -> datetime:
        """Crypto sessions roll over at 00:00 UTC; NSE/BSE sessions follow Asia/Kolkata."""
        return datetime.now(timezone.utc) if symbol.endswith("-USD") else datetime.now(self._ist)

    def ingest_feeds(self, feeds: dict[str, Any], ts_date: str | None = None) -> dict[str, pd.DataFrame]:
        """Update in-memory session OHLCV bars and raw tick ring buffer from decoded feeds."""
        with self._lock:
            return self._ingest_locked(feeds, ts_date)

    def _ingest_locked(self, feeds: dict[str, Any], ts_date: str | None) -> dict[str, pd.DataFrame]:
        updated: dict[str, str] = {}

        for symbol, entry in feeds.items():
            clock = self._session_clock(symbol)
            day = ts_date or clock.date().isoformat()
            tick_ts = clock.isoformat()
            ff = entry.get("fullFeed", entry)
            mff = ff.get("marketFF", ff.get("indexFF", ff))
            ltpc = mff.get("ltpc", entry.get("ltpc", {}))
            ltp = ltpc.get("ltp")
            if ltp is None:
                continue
            price = float(ltp)
            if price <= 0:
                continue

            raw_vtt = mff.get("vtt")
            ltq = float(ltpc.get("ltq") or 0.0)
            vtt = float(raw_vtt) if raw_vtt is not None else None
            cp = float(ltpc.get("cp") or 0.0)
            oi = float(mff.get("oi") or 0.0)

            buf = self._ticks.setdefault(symbol, deque(maxlen=self._max_ticks))
            buf.append(
                {
                    "ts": tick_ts,
                    "ltp": price,
                    "ltq": ltq,
                    "vtt": vtt,
                    "cp": cp,
                    "oi": oi,
                }
            )

            key = (symbol, day)
            if key not in self._bars:
                init_vol = vtt if vtt is not None else ltq
                self._bars[key] = {"open": price, "high": price, "low": price, "close": price, "volume": init_vol}
            else:
                bar = self._bars[key]
                bar["high"] = max(bar["high"], price)
                bar["low"] = min(bar["low"], price)
                bar["close"] = price
                if vtt is not None:
                    bar["volume"] = max(bar["volume"], vtt)
                else:
                    bar["volume"] += ltq
            updated[symbol] = day
            self._latest_day[symbol] = day

        return {sym: pd.DataFrame([{"ts": day, **self._bars[(sym, day)]}]) for sym, day in updated.items()}

    def snapshot_bars(self) -> dict[str, dict[str, Any]]:
        """Copy of each symbol's current-session partial bar, for throttled persistence."""
        with self._lock:
            return {
                sym: {"session_date": day, **self._bars[(sym, day)]}
                for sym, day in self._latest_day.items()
                if (sym, day) in self._bars
            }

    def get_ticks(self, symbol: str | None = None, limit: int = 100) -> dict[str, list[dict[str, Any]]]:
        """Return recent raw ticks (newest first) for one symbol or all active symbols."""
        with self._lock:
            return self._get_ticks_locked(symbol, limit)

    def _get_ticks_locked(self, symbol: str | None, limit: int) -> dict[str, list[dict[str, Any]]]:
        if symbol:
            buf = self._ticks.get(symbol)
            items = list(buf)[-limit:] if buf else []
            items.reverse()
            return {symbol: items}
        out: dict[str, list[dict[str, Any]]] = {}
        for sym, buf in self._ticks.items():
            items = list(buf)[-limit:]
            items.reverse()
            out[sym] = items
        return out

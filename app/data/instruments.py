"""Upstox NSE/BSE instrument master catalog with local caching and fast search."""

from __future__ import annotations

import gzip
import json
import logging
import time
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

UPSTOX_MASTER_URLS = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    "BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz",
}

FALLBACK_INSTRUMENTS: list[dict[str, str]] = [
    {"instrument_key": "NSE_EQ|INE002A01018", "trading_symbol": "RELIANCE", "name": "Reliance Industries Ltd", "exchange": "NSE", "segment": "NSE_EQ", "instrument_type": "EQ"},
    {"instrument_key": "NSE_EQ|INE467B01029", "trading_symbol": "TCS", "name": "Tata Consultancy Services Ltd", "exchange": "NSE", "segment": "NSE_EQ", "instrument_type": "EQ"},
    {"instrument_key": "NSE_EQ|INE040A01034", "trading_symbol": "HDFCBANK", "name": "HDFC Bank Ltd", "exchange": "NSE", "segment": "NSE_EQ", "instrument_type": "EQ"},
    {"instrument_key": "NSE_EQ|INE009A01021", "trading_symbol": "INFY", "name": "Infosys Ltd", "exchange": "NSE", "segment": "NSE_EQ", "instrument_type": "EQ"},
    {"instrument_key": "NSE_EQ|INE090A01021", "trading_symbol": "ICICIBANK", "name": "ICICI Bank Ltd", "exchange": "NSE", "segment": "NSE_EQ", "instrument_type": "EQ"},
    {"instrument_key": "NSE_INDEX|Nifty 50", "trading_symbol": "NIFTY", "name": "Nifty 50 Index", "exchange": "NSE", "segment": "NSE_INDEX", "instrument_type": "INDEX"},
    {"instrument_key": "NSE_INDEX|Nifty Bank", "trading_symbol": "BANKNIFTY", "name": "Nifty Bank Index", "exchange": "NSE", "segment": "NSE_INDEX", "instrument_type": "INDEX"},
]


class InstrumentCatalog:
    """In-memory + disk-cached Upstox instrument search catalog."""

    def __init__(self, cache_path: Path, ttl_seconds: int = 86400) -> None:
        self.cache_path = Path(cache_path)
        self.ttl_seconds = ttl_seconds
        self._items: list[dict[str, str]] | None = None

    def _download_exchange(self, exchange: str, url: str) -> list[dict[str, str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "BlogsPro-Engine/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = gzip.decompress(resp.read())
        data = json.loads(raw)
        items: list[dict[str, str]] = []
        for row in data:
            seg = str(row.get("segment") or "")
            itype = str(row.get("instrument_type") or "")
            # Keep equities, ETFs, indices, and Futures (FUT)
            if seg not in ("NSE_EQ", "BSE_EQ", "NSE_INDEX", "BSE_INDEX", "NSE_FO", "BSE_FO"):
                continue
            if seg in ("NSE_FO", "BSE_FO") and itype not in ("FUT",):
                continue
            key = str(row.get("instrument_key") or "")
            sym = str(row.get("trading_symbol") or "")
            if not key or not sym:
                continue
            items.append(
                {
                    "instrument_key": key,
                    "trading_symbol": sym,
                    "name": str(row.get("name") or sym),
                    "exchange": exchange,
                    "segment": seg,
                    "instrument_type": itype,
                }
            )
        return items

    def _load(self, force_refresh: bool = False) -> list[dict[str, str]]:
        if self._items is not None and not force_refresh:
            return self._items

        if not force_refresh and self.cache_path.exists():
            age = time.time() - self.cache_path.stat().st_mtime
            if age < self.ttl_seconds:
                try:
                    self._items = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    return self._items
                except Exception:
                    pass

        combined: list[dict[str, str]] = []
        for exch, url in UPSTOX_MASTER_URLS.items():
            try:
                combined.extend(self._download_exchange(exch, url))
            except Exception as exc:
                logger.warning("Failed to fetch %s instrument master: %s", exch, exc)

        if combined:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(combined), encoding="utf-8")
            self._items = combined
            return self._items

        self._items = list(FALLBACK_INSTRUMENTS)
        return self._items

    def search(self, query: str = "", exchange: str = "ALL", limit: int = 30) -> dict[str, Any]:
        """Search instruments by trading symbol, name, or instrument_key."""
        items = self._load()
        q = query.strip().upper()
        ex = exchange.strip().upper()

        if ex in ("", "ALL"):
            filtered = [i for i in items if i["segment"] not in ("NSE_FO", "BSE_FO")]
        elif ex == "FO":
            filtered = [i for i in items if i["segment"] in ("NSE_FO", "BSE_FO")]
        else:
            filtered = [i for i in items if i["exchange"] == ex]
        if not q:
            # Prioritize indices and top equities when query is empty
            return {"total": len(filtered), "items": filtered[:limit]}

        exact: list[dict[str, str]] = []
        prefix: list[dict[str, str]] = []
        contains: list[dict[str, str]] = []

        for item in filtered:
            sym_u = item["trading_symbol"].upper()
            name_u = item["name"].upper()
            key_u = item["instrument_key"].upper()
            if sym_u == q or key_u == q:
                exact.append(item)
            elif sym_u.startswith(q):
                prefix.append(item)
            elif q in sym_u or q in name_u or q in key_u:
                contains.append(item)

        matches = (exact + prefix + contains)[:limit]
        return {"total": len(filtered), "items": matches}

"""CLI: Multi-Timeframe Confluence (15m + 1h + 1d) decision scanner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ConfluenceRequest
from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Timeframe Confluence decision.")
    parser.add_argument("--symbol", default=None, help="Single symbol (omit to scan default watchlist)")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--timeframes", nargs="+", default=["15m", "1h", "1d"])
    args = parser.parse_args()

    svc = EngineService()
    targets = [args.symbol] if args.symbol else svc._default_watchlist()
    out = [
        svc.confluence_decision(ConfluenceRequest(symbol=s, horizon=args.horizon, timeframes=args.timeframes))
        for s in targets
    ]
    print(json.dumps(out[0] if args.symbol else out, indent=2))


if __name__ == "__main__":
    main()

"""CLI: Multi-Stock Universe Screener across watchlist or custom symbols."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ScreenRequest
from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen NSE watchlist or custom symbols.")
    parser.add_argument("--symbols", nargs="*", default=None, help="Optional list of symbols")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--timeframe", default="1d", choices=["5m", "15m", "1h", "1d", "1w"])
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--include-fno", action="store_true")
    args = parser.parse_args()

    svc = EngineService()
    res = svc.screen_universe(
        ScreenRequest(
            symbols=args.symbols,
            horizon=args.horizon,
            timeframe=args.timeframe,
            top_n=args.top_n,
            include_fno=args.include_fno,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""CLI: Reconcile open Paper Trade Journal positions against latest OHLCV bars."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile Paper Trade Journal.")
    parser.add_argument("--symbol", default=None, help="Optional symbol filter")
    args = parser.parse_args()

    svc = EngineService()
    res = svc.reconcile_paper_trades(symbol=args.symbol)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

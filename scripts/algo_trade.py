"""CLI: Upstox V3 Algo Account & Risk-Gated Decision Execution (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ExecuteDecisionRequest
from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Upstox V3 Algo CLI.")
    parser.add_argument("--account", action="store_true", help="Print live Upstox margin, positions, holdings, and orders")
    parser.add_argument("--symbol", default="NSE_EQ|INE090A01021")
    parser.add_argument("--capital", type=float, default=50000.0)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--timeframe", default="1h", choices=["5m", "15m", "1h", "1d", "1w"])
    parser.add_argument("--product", default="I", choices=["I", "D"])
    parser.add_argument("--live", action="store_true", help="Execute live order (requires ALGO_LIVE_TRADING=true)")
    args = parser.parse_args()

    svc = EngineService()
    if args.account:
        acc = svc.get_algo_account()
        print(json.dumps(acc, indent=2))
        if acc.get("errors"):
            sys.exit(1)
        return

    res = svc.execute_decision_order(
        ExecuteDecisionRequest(
            symbol=args.symbol,
            capital_inr=args.capital,
            horizon=args.horizon,
            timeframe=args.timeframe,
            product=args.product,
            dry_run=not args.live,
            confirm_live=args.live,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

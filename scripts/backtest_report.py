"""CLI: Run walk-forward backtest and accuracy progression report for a symbol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest report.")
    parser.add_argument("--symbol", default="NSE_EQ|INE002A01018")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--timeframe", default="1d", choices=["5m", "15m", "1h", "1d", "1w"])
    parser.add_argument("--train-window", type=int, default=120)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=15.0)
    args = parser.parse_args()

    svc = EngineService()
    bt = svc.backtest(
        symbol=args.symbol,
        horizon=args.horizon,
        train_window=args.train_window,
        step_size=args.step_size,
        cost_bps=args.cost_bps,
        timeframe=args.timeframe,
    )
    print(json.dumps(bt, indent=2))


if __name__ == "__main__":
    main()

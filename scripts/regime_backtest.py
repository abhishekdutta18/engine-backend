"""CLI: replay the regime classifier day by day over stored history and report forward outcomes.

Every row of the history is computed from data up to that date only (app/regime/history.py), so
the regime column is what the live endpoint would have said on that day. VTS here is the VIX
proxy; chain-based VTS has no stored history.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings
from app.regime.backtest import evaluate_regimes, forward_returns
from app.regime.config import DEFAULT_STRESS_POLICY, STRESS_POLICIES
from app.regime.history import regime_history
from app.regime.store import UniverseStore


def describe(history: pd.DataFrame) -> None:
    print(f"history: {history.index[0]:%Y-%m-%d} .. {history.index[-1]:%Y-%m-%d}, {len(history)} sessions")
    print("persistence states:", history["state"].value_counts().to_dict())
    print("regime switches:", int((history["regime"] != history["regime"].shift()).sum() - 1))
    print("VTS coverage:", f"{history['vts'].notna().mean():.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest regime calls against forward index returns.")
    parser.add_argument("--db", default=None, help="SQLite path (default: ENGINE_DB_PATH)")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--csv", default=None, help="Optional path to write the full daily history")
    parser.add_argument("--stress-policy", choices=STRESS_POLICIES, default=DEFAULT_STRESS_POLICY)
    args = parser.parse_args()

    panel = UniverseStore(Path(args.db) if args.db else load_settings().db_path).load_panel()
    if panel.closes.empty:
        sys.exit("universe_eod is empty: run scripts/fetch_breadth_history.py first")
    history = regime_history(panel, args.stress_policy)
    print(f"stress_policy: {args.stress_policy}")
    scored = history[history["z"].notna()]
    describe(scored)

    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        for h in args.horizons:
            print(f"\n-- forward {h}-session index log return by regime --")
            print(evaluate_regimes(scored, horizon=h))
            fwd = forward_returns(scored["index_close"], h)
            ic = scored["breadth"].corr(fwd, method="spearman")
            print(f"Spearman(breadth, fwd{h}) = {ic:.3f}  (overlapping windows: not an independent-sample stat)")

    if args.csv:
        scored.to_csv(args.csv)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()

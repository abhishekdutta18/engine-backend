"""Post-market watchlist sync CLI for systemd timer execution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.service import EngineService


def main() -> None:
    svc = EngineService()
    res = svc.sync_watchlist(horizon=svc.settings.default_horizon_days, timeframe="1d", lookback_days=30)
    print(json.dumps(res, indent=2))
    if res.get("errors") or not res.get("synced"):
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Autonomous Paper-Trading Autopilot CLI for systemd timer execution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import AutopilotRunRequest
from app.service import EngineService


def main() -> None:
    svc = EngineService()
    res = svc.run_autopilot_cycle(AutopilotRunRequest(budget_inr=100000.0, horizon=5, timeframe="1h"))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

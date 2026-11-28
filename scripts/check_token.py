"""CLI: Check Upstox JWT expiry status (exits non-zero if expired or expiring soon)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.service import EngineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Upstox JWT expiry.")
    parser.add_argument("--warn-hours", type=float, default=2.0)
    args = parser.parse_args()

    svc = EngineService()
    status = svc.feed_router.upstox.inspect_token_status(warn_hours=args.warn_hours)
    print(json.dumps(status, indent=2))
    if status.get("expired") or status.get("expiring_soon"):
        sys.exit(1)


if __name__ == "__main__":
    main()

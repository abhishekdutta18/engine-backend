"""Smoke tests for all CLI scripts in scripts/."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


@pytest.mark.parametrize(
    "script_name",
    [
        "sync_market.py",
        "screen_universe.py",
        "confluence_scan.py",
        "reconcile_journal.py",
        "algo_trade.py",
        "check_token.py",
        "backtest_report.py",
        "train_timesfm_lora.py",
    ],
)
def test_script_help_exits_zero(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

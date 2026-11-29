"""Shared engine constants (trading actions, kill-switch flag, persistence cadence, option brackets)."""

from __future__ import annotations

NON_ENTRY_ACTIONS = frozenset({"HOLD", "SELL", "REDUCE"})
TRADING_HALTED_FLAG = "trading_halted"
TICK_RECONCILE_INTERVAL_SEC = 5.0
BRACKET_WARNING = "Manual or GTT stop-loss required; entry order placed without broker SL leg"
NSE_OPTION_SL_FRACTION = 0.65
NSE_OPTION_TARGET_MULTIPLE = 1.60

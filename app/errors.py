"""Domain exceptions that the HTTP layer maps to specific status codes."""

from __future__ import annotations

from typing import Any


class DuplicateOrderError(ValueError):
    """Raised when a live order reuses an idempotency key that was already submitted (HTTP 409)."""

    def __init__(self, idempotency_key: str, existing: dict[str, Any]) -> None:
        super().__init__(f"Order with idempotency_key '{idempotency_key}' was already submitted")
        self.idempotency_key = idempotency_key
        self.existing = existing


class TradingHaltedError(RuntimeError):
    """Raised when the runtime kill switch is engaged and a live order is attempted (HTTP 423)."""

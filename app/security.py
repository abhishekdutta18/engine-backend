"""API-key authentication helpers for the engine's HTTP surface.

Two guard levels are exposed:
- `check_api_key`: when ENGINE_API_KEY is configured, the caller must present it
  (``X-API-Key`` header or ``Authorization: Bearer <key>``); when unset, the route stays open
  for local development.
- `check_execution_key`: like `check_api_key`, but routes that can move money or spend third-party
  API quota are refused with HTTP 503 when ENGINE_API_KEY is unset, so a misconfigured deploy
  fails closed instead of exposing live order placement.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping

from fastapi import HTTPException

API_KEY_HEADER = "x-api-key"
BEARER_PREFIX = "bearer "


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    """Return the presented key from X-API-Key or an Authorization Bearer header, if any."""
    direct = headers.get(API_KEY_HEADER)
    if direct:
        return direct.strip()
    auth = headers.get("authorization", "")
    if auth.lower().startswith(BEARER_PREFIX):
        token = auth[len(BEARER_PREFIX):].strip()
        return token or None
    return None


def keys_match(provided: str | None, expected: str) -> bool:
    """Constant-time comparison so response timing does not leak key prefixes."""
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def check_api_key(headers: Mapping[str, str], expected: str | None) -> None:
    """Raise 401 when a key is configured and the request does not carry it."""
    if expected is None:
        return
    if not keys_match(extract_api_key(headers), expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def check_execution_key(headers: Mapping[str, str], expected: str | None) -> None:
    """Fail closed (503) when no key is configured; otherwise enforce it like `check_api_key`."""
    if expected is None:
        raise HTTPException(
            status_code=503,
            detail="ENGINE_API_KEY is not configured; execution and LLM scoring endpoints are disabled",
        )
    check_api_key(headers, expected)

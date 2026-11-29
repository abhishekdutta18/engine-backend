"""Groq regime sidecar scoring and point-in-time LLM signal listing."""

from __future__ import annotations

from typing import Any

from app.engine.base import EngineState
from app.models.llm_worker import compute_decayed_llm_signal
from app.schemas import LLMScoreRequest


class LLMSignalsMixin(EngineState):
    """Groq regime sidecar scoring and point-in-time LLM signal listing."""

    async def score_llm_text(self, req: LLMScoreRequest) -> dict[str, Any]:
        """Asynchronously score unstructured news/filing via Groq sidecar and persist to SQLite."""
        scored = await self.llm_sidecar.score_text(
            symbol=req.symbol,
            text=req.text,
            published_at=req.published_at,
            deep_reasoning=req.deep_reasoning,
            ttl_hours=req.ttl_hours,
        )
        is_fallback = bool(scored.pop("is_fallback", False))
        if is_fallback:
            # Neutral fail-open results are returned to the caller but never stored, so an outage
            # cannot masquerade as a fresh "benign" signal in the journal or the UI history.
            return {**scored, "persisted": False}
        return {**self.storage.save_llm_signal(**scored), "persisted": True}

    def get_llm_signals(self, symbol: str | None = None, limit: int = 50) -> dict[str, Any]:
        """Return active decayed signal for a symbol (if given) and recent Groq sidecar records."""
        active = None
        if symbol:
            _, _, active = compute_decayed_llm_signal(self.storage.load_active_llm_signal(symbol))
        return {"active": active, "signals": self.storage.list_llm_signals(limit=limit)}

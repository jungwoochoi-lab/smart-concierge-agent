"""Sliding-window + summarization history compaction to prevent context bloat."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

from concierge_agent.models.schemas import CompactedHistory, ConversationTurn
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.pii_redactor import redact_text

logger = get_logger("memory.compaction")

_KEY_FACT_PATTERN = re.compile(
    r"(?:\b(?:ICN|NRT|HND|SFO|JFK|CDG|LHR)\b"
    r"|\b(?:Tokyo|Paris|London|Seoul)\b"
    r"|\b20\d{2}-\d{2}-\d{2}\b"
    r"|\$\d+(?:,\d{3})*(?:\.\d{2})?"
    r"|\b(?:FL|HTL|BK|EXP)-[A-Z0-9-]+\b"
    r"|\b(?:budget|vegetarian|aisle|window|nonstop|cancel|confirm|hotel|flight)\b)",
    re.IGNORECASE,
)


def estimate_token_count(text: str) -> int:
    """Estimate LLM token usage (~4 characters per token, minimum 1 for non-empty text)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class SlidingWindowHistoryCompactor:
    """Compacts long multi-turn histories by summarizing evicted turns and keeping recent context.

    Triggers automatically when either ``len(turns) > max_turns`` or total estimated tokens
    exceed ``max_token_budget``. All output summaries and retained turns are PII-redacted.
    """

    def __init__(
        self,
        *,
        max_turns: int = 8,
        max_token_budget: int = 2400,
        recent_turns_to_keep: int = 4,
        summarizer_fn: Callable[[list[ConversationTurn], str], str] | None = None,
    ) -> None:
        if recent_turns_to_keep >= max_turns:
            raise ValueError("recent_turns_to_keep must be strictly less than max_turns.")
        self.max_turns = max_turns
        self.max_token_budget = max_token_budget
        self.recent_turns_to_keep = recent_turns_to_keep
        self._summarizer_fn = summarizer_fn

    def estimate_history_tokens(
        self, turns: list[ConversationTurn], prior_summary: str = ""
    ) -> int:
        """Compute total estimated tokens across prior summary and all conversation turns."""
        total = estimate_token_count(prior_summary)
        for turn in turns:
            total += estimate_token_count(turn.content) + 4
        return total

    def should_compact(self, turns: list[ConversationTurn], prior_summary: str = "") -> bool:
        """Return True if history exceeds configured turn or token thresholds."""
        if len(turns) <= self.recent_turns_to_keep:
            return False
        if len(turns) > self.max_turns:
            return True
        return self.estimate_history_tokens(turns, prior_summary) > self.max_token_budget

    def _extractive_summarize(
        self,
        evicted_turns: list[ConversationTurn],
        prior_summary: str = "",
    ) -> str:
        """Build a concise, deterministic, PII-redacted travel digest from evicted turns."""
        highlights: list[str] = []
        if prior_summary.strip():
            highlights.append(f"Earlier summary: {redact_text(prior_summary.strip())}")

        key_signals: list[str] = []
        for turn in evicted_turns:
            safe_text = redact_text(turn.content.strip())
            if not safe_text:
                continue
            matches = _KEY_FACT_PATTERN.findall(safe_text)
            snippet = safe_text[:140] + ("..." if len(safe_text) > 140 else "")
            if matches or turn.role == "user":
                key_signals.append(f"[{turn.role}] {snippet}")

        if not key_signals:
            key_signals = [
                f"[{turn.role}] {redact_text(turn.content[:100])}"
                for turn in evicted_turns[-3:]
            ]

        # Cap digest size so repeated compactions remain strictly bounded in token length.
        capped = key_signals[-6:]
        highlights.append("Compacted facts: " + " | ".join(capped))
        summary = " ".join(highlights)
        if len(summary) > 1000:
            summary = summary[-1000:]
        return redact_text(summary)

    def compact(
        self,
        turns: list[ConversationTurn],
        *,
        prior_summary: str = "",
        session_id: str | None = None,
    ) -> CompactedHistory:
        """Compact conversation history if it exceeds turn or token thresholds."""
        tokens_before = self.estimate_history_tokens(turns, prior_summary)
        safe_turns = [
            ConversationTurn(
                role=t.role,
                content=redact_text(t.content),
                turn_index=idx,
                metadata=t.metadata,
            )
            for idx, t in enumerate(turns)
        ]

        if not self.should_compact(safe_turns, prior_summary):
            return CompactedHistory(
                was_compacted=False,
                original_turn_count=len(safe_turns),
                compacted_turn_count=len(safe_turns),
                estimated_tokens_before=tokens_before,
                estimated_tokens_after=tokens_before,
                summary=redact_text(prior_summary),
                retained_turns=safe_turns,
            )

        split_idx = max(1, len(safe_turns) - self.recent_turns_to_keep)
        evicted = safe_turns[:split_idx]
        retained = safe_turns[split_idx:]

        if self._summarizer_fn is not None:
            raw_summary = self._summarizer_fn(evicted, prior_summary)
            summary = redact_text(raw_summary)
        else:
            summary = self._extractive_summarize(evicted, prior_summary)

        summary_turn = ConversationTurn(
            role="system",
            content=f"[Compacted Conversation Summary] {summary}",
            turn_index=0,
            metadata={"compacted": True, "evicted_turns": len(evicted)},
        )
        final_turns = [summary_turn] + [
            ConversationTurn(
                role=t.role,
                content=t.content,
                turn_index=i + 1,
                metadata=t.metadata,
            )
            for i, t in enumerate(retained)
        ]
        tokens_after = self.estimate_history_tokens(final_turns)

        logger.info(
            event="history_compacted",
            message=(
                f"Compacted conversation history from {len(safe_turns)} turns "
                f"({tokens_before} est. tokens) to {len(final_turns)} turns "
                f"({tokens_after} est. tokens)."
            ),
            session_id=session_id,
            data={
                "original_turns": len(safe_turns),
                "retained_turns": len(retained),
                "evicted_turns": len(evicted),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
            },
        )

        return CompactedHistory(
            was_compacted=True,
            original_turn_count=len(safe_turns),
            compacted_turn_count=len(final_turns),
            estimated_tokens_before=tokens_before,
            estimated_tokens_after=tokens_after,
            summary=summary,
            retained_turns=final_turns,
        )


def build_adk_events_compaction_config(
    compaction_interval: int = 4,
    overlap_size: int = 1,
) -> Any | None:
    """Create ADK native EventsCompactionConfig when supported by the installed ADK version."""
    try:
        from google.adk.apps.app import EventsCompactionConfig

        return EventsCompactionConfig(
            compaction_interval=compaction_interval,
            overlap_size=overlap_size,
        )
    except Exception:
        return None

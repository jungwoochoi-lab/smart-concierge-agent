"""Structured JSON logging with automatic OpenTelemetry trace binding and PII redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from concierge_agent.observability.pii_redactor import redact_payload, redact_text
from concierge_agent.observability.tracing import get_current_trace_context

_RESERVED_EXTRA_KEYS = {
    "event",
    "trace_id",
    "span_id",
    "session_id",
    "agent_name",
    "tool_name",
    "model_name",
    "data",
}


class StructuredJsonFormatter(logging.Formatter):
    """Formats every log entry as a single-line PII-redacted JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        active_trace_id, active_span_id = get_current_trace_context()
        trace_id = getattr(record, "trace_id", None) or active_trace_id
        span_id = getattr(record, "span_id", None) or active_span_id

        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "log"),
            "message": redact_text(record.getMessage()),
            "trace_id": trace_id,
            "span_id": span_id,
            "session_id": getattr(record, "session_id", None),
            "agent_name": getattr(record, "agent_name", None),
            "tool_name": getattr(record, "tool_name", None),
            "model_name": getattr(record, "model_name", None),
        }

        data = getattr(record, "data", None)
        if data is not None:
            payload["data"] = redact_payload(data)

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False, default=str)


class ConciergeLogger:
    """Thin structured logging facade ensuring consistent metadata and intent/outcome trails."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @property
    def raw_logger(self) -> logging.Logger:
        return self._logger

    def log_event(
        self,
        level: int,
        event: str,
        message: str,
        *,
        session_id: str | None = None,
        agent_name: str | None = None,
        tool_name: str | None = None,
        model_name: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        extra = {
            "event": event,
            "session_id": session_id,
            "agent_name": agent_name,
            "tool_name": tool_name,
            "model_name": model_name,
            "trace_id": trace_id,
            "span_id": span_id,
            "data": data or {},
        }
        self._logger.log(level, message, extra=extra)

    def info(self, event: str, message: str, **kwargs: Any) -> None:
        self.log_event(logging.INFO, event, message, **kwargs)

    def warning(self, event: str, message: str, **kwargs: Any) -> None:
        self.log_event(logging.WARNING, event, message, **kwargs)

    def error(self, event: str, message: str, **kwargs: Any) -> None:
        self.log_event(logging.ERROR, event, message, **kwargs)

    def log_tool_intended_action(
        self,
        *,
        agent_name: str,
        tool_name: str,
        tool_args: dict[str, Any],
        risk_level: str,
        intended_action: str,
        session_id: str | None = None,
    ) -> None:
        """Explicitly log an agent's intended action BEFORE tool execution."""
        self.info(
            event="tool_intended_action",
            message=f"Agent '{agent_name}' intends to invoke '{tool_name}': {intended_action}",
            session_id=session_id,
            agent_name=agent_name,
            tool_name=tool_name,
            data={
                "phase": "before_tool",
                "intended_action": intended_action,
                "risk_level": risk_level,
                "tool_args": redact_payload(tool_args),
            },
        )

    def log_tool_actual_outcome(
        self,
        *,
        agent_name: str,
        tool_name: str,
        outcome_status: str,
        outcome_payload: Any,
        latency_ms: float,
        session_id: str | None = None,
    ) -> None:
        """Explicitly log the actual tool outcome AFTER tool execution (or block)."""
        level = logging.WARNING if outcome_status in {"error", "blocked_by_hitl"} else logging.INFO
        self.log_event(
            level,
            event="tool_actual_outcome",
            message=(
                f"Tool '{tool_name}' completed for agent '{agent_name}' "
                f"with status '{outcome_status}' in {latency_ms:.2f}ms"
            ),
            session_id=session_id,
            agent_name=agent_name,
            tool_name=tool_name,
            data={
                "phase": "after_tool",
                "outcome_status": outcome_status,
                "latency_ms": round(latency_ms, 2),
                "outcome": redact_payload(outcome_payload),
            },
        )


def configure_logging(level: str = "INFO", stream: Any = None) -> logging.Logger:
    """Configure the root `concierge_agent` logger with StructuredJsonFormatter."""
    base_logger = logging.getLogger("concierge_agent")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    base_logger.setLevel(numeric_level)
    base_logger.propagate = False

    if not base_logger.handlers:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(StructuredJsonFormatter())
        base_logger.addHandler(handler)
    else:
        for handler in base_logger.handlers:
            handler.setFormatter(StructuredJsonFormatter())
    return base_logger


def get_logger(name: str = "concierge_agent") -> ConciergeLogger:
    """Return a structured ConciergeLogger bound to the configured JSON formatter."""
    root = logging.getLogger("concierge_agent")
    if not root.handlers:
        configure_logging()
    logger_name = name if name.startswith("concierge_agent") else f"concierge_agent.{name}"
    return ConciergeLogger(logging.getLogger(logger_name))

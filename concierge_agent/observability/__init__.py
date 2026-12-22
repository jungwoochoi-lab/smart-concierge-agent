"""Observability package: structured JSON logging, OpenTelemetry tracing, and PII redaction."""

from concierge_agent.observability.logger import (
    ConciergeLogger,
    StructuredJsonFormatter,
    configure_logging,
    get_logger,
)
from concierge_agent.observability.pii_redactor import (
    PIIRedactor,
    pii_redactor,
    redact_payload,
    redact_text,
)
from concierge_agent.observability.tracing import (
    TracingManager,
    configure_tracing,
    get_current_trace_context,
    get_tracer,
    start_agent_span,
    start_request_span,
    start_tool_span,
    traced_span,
    tracing_manager,
)

__all__ = [
    "ConciergeLogger",
    "PIIRedactor",
    "StructuredJsonFormatter",
    "TracingManager",
    "configure_logging",
    "configure_tracing",
    "get_current_trace_context",
    "get_logger",
    "get_tracer",
    "pii_redactor",
    "redact_payload",
    "redact_text",
    "start_agent_span",
    "start_request_span",
    "start_tool_span",
    "traced_span",
    "tracing_manager",
]

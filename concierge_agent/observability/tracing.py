"""OpenTelemetry distributed tracing setup for requests, sub-agents, models, and tools."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode, Tracer


class TracingManager:
    """Manages an OpenTelemetry TracerProvider and span exporters for the concierge app."""

    def __init__(self) -> None:
        self._provider: TracerProvider | None = None
        self._memory_exporter: InMemorySpanExporter | None = None
        self._service_name: str = "smart-concierge-agent"

    def configure(
        self,
        service_name: str = "smart-concierge-agent",
        *,
        enable_console_export: bool = False,
        enable_in_memory_export: bool = True,
        force_reconfigure: bool = False,
    ) -> TracerProvider:
        """Initialize or retrieve the configured OpenTelemetry TracerProvider."""
        if self._provider is not None and not force_reconfigure:
            return self._provider

        self._service_name = service_name
        resource = Resource.create(
            {
                "service.name": service_name,
                "service.namespace": "smart-concierge",
                "deployment.mode": "synthetic-demo",
            }
        )
        provider = TracerProvider(resource=resource)

        if enable_in_memory_export:
            self._memory_exporter = InMemorySpanExporter()
            provider.add_span_processor(SimpleSpanProcessor(self._memory_exporter))
        else:
            self._memory_exporter = None

        if enable_console_export:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        self._provider = provider
        try:
            trace.set_tracer_provider(provider)
        except Exception:
            # OpenTelemetry warns/ignores if a global provider is already locked;
            # keep our provider accessible through get_tracer().
            pass
        return provider

    def get_tracer(self, instrumentation_name: str = "smart_concierge_agent") -> Tracer:
        """Return a Tracer bound to this manager's configured TracerProvider."""
        if self._provider is None:
            self.configure()
        assert self._provider is not None
        return self._provider.get_tracer(instrumentation_name)

    def get_recorded_spans(self) -> list[ReadableSpan]:
        """Return all finished spans captured by the in-memory exporter."""
        if self._memory_exporter is None:
            return []
        return list(self._memory_exporter.get_finished_spans())

    def clear_recorded_spans(self) -> None:
        """Clear spans stored in the in-memory exporter (useful in tests/evals)."""
        if self._memory_exporter is not None:
            self._memory_exporter.clear()


tracing_manager = TracingManager()


def configure_tracing(
    service_name: str = "smart-concierge-agent",
    *,
    enable_console_export: bool = False,
    enable_in_memory_export: bool = True,
    force_reconfigure: bool = False,
) -> TracerProvider:
    """Configure global tracing for the concierge agent."""
    return tracing_manager.configure(
        service_name=service_name,
        enable_console_export=enable_console_export,
        enable_in_memory_export=enable_in_memory_export,
        force_reconfigure=force_reconfigure,
    )


def get_tracer(instrumentation_name: str = "smart_concierge_agent") -> Tracer:
    """Retrieve the configured OpenTelemetry tracer."""
    return tracing_manager.get_tracer(instrumentation_name)


def get_current_trace_context() -> tuple[str, str]:
    """Return active (trace_id_hex, span_id_hex) or zeroed IDs if outside a span."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is None or not ctx.is_valid:
        return ("0" * 32, "0" * 16)
    return (f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}")


def _set_safe_attributes(span: Span, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            span.set_attribute(key, value)
        else:
            span.set_attribute(key, str(value))


@contextmanager
def traced_span(
    name: str,
    *,
    attributes: dict[str, Any] | None = None,
    instrumentation_name: str = "smart_concierge_agent",
) -> Iterator[Span]:
    """Context manager creating a child OpenTelemetry span under the current trace."""
    tracer = get_tracer(instrumentation_name)
    with tracer.start_as_current_span(name) as span:
        if attributes:
            _set_safe_attributes(span, attributes)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


@contextmanager
def start_request_span(
    session_id: str,
    user_id: str,
    *,
    request_channel: str = "cli",
) -> Iterator[Span]:
    """Root span wrapping an incoming user request."""
    with traced_span(
        "concierge.user_request",
        attributes={
            "concierge.span_kind": "request",
            "concierge.session_id": session_id,
            "concierge.user_id": user_id,
            "concierge.channel": request_channel,
        },
    ) as span:
        yield span


@contextmanager
def start_agent_span(
    agent_name: str,
    *,
    model_name: str | None = None,
    session_id: str | None = None,
) -> Iterator[Span]:
    """Child span wrapping a coordinator or sub-agent invocation."""
    with traced_span(
        f"concierge.agent.{agent_name}",
        attributes={
            "concierge.span_kind": "agent",
            "concierge.agent_name": agent_name,
            "concierge.model_name": model_name,
            "concierge.session_id": session_id,
        },
    ) as span:
        yield span


@contextmanager
def start_tool_span(
    tool_name: str,
    *,
    agent_name: str | None = None,
    risk_level: str = "low",
    session_id: str | None = None,
) -> Iterator[Span]:
    """Child span wrapping a tool call inside an agent invocation."""
    with traced_span(
        f"concierge.tool.{tool_name}",
        attributes={
            "concierge.span_kind": "tool",
            "concierge.tool_name": tool_name,
            "concierge.agent_name": agent_name,
            "concierge.risk_level": risk_level,
            "concierge.session_id": session_id,
        },
    ) as span:
        yield span

"""Area 4 tests: Structured JSON logging (no print), intent+outcome logs, OTel spans, PII redaction."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from concierge_agent.callbacks import ConciergeGovernancePlugin
from concierge_agent.memory import AsyncMemoryManager, SlidingWindowHistoryCompactor
from concierge_agent.observability import (
    pii_redactor,
    start_request_span,
    tracing_manager,
)
from concierge_agent.tools import search_synthetic_flights


def test_no_print_statements_inside_concierge_package() -> None:
    """Library code under concierge_agent/ must use structured JSON logging, never print()."""
    package_root = Path(__file__).resolve().parents[1] / "concierge_agent"
    offenders: list[str] = []
    for py_file in package_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{py_file.relative_to(package_root)}:{node.lineno}")
    assert offenders == [], f"Found forbidden print() calls: {offenders}"


def test_pii_redactor_masks_all_sensitive_categories() -> None:
    """PIIRedactor must mask email, phone, credit card, SSN/gov ID, passport, and API keys."""
    sample = (
        "Guest email: jane.doe@example.com, phone: +1-555-867-5309 or 010-9876-5432, "
        "card: 4532-1234-5678-9010, ssn: 123-45-6789, passport no: M12345678, "
        "token: Bearer secretTokenValue123456."
    )
    detected = pii_redactor.detect_pii_types(sample)
    assert {"email", "phone", "credit_card", "gov_id", "passport", "secret"}.issubset(
        set(detected)
    )

    redacted = pii_redactor.redact_text(sample)
    for raw_secret in (
        "jane.doe@example.com",
        "555-867-5309",
        "010-9876-5432",
        "4532-1234-5678-9010",
        "123-45-6789",
        "M12345678",
        "secretTokenValue123456",
    ):
        assert raw_secret not in redacted

    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_CARD]" in redacted
    assert "[REDACTED_GOV_ID]" in redacted
    assert "[REDACTED_PASSPORT]" in redacted
    assert "[REDACTED_SECRET]" in redacted

    nested = pii_redactor.redact_payload(
        {
            "guest_email": "hidden@example.org",
            "metadata": {"card_number": "1234", "note": "Reach me at 010-2222-3333"},
        }
    )
    assert nested["guest_email"] == "[REDACTED_EMAIL]"
    assert nested["metadata"]["card_number"] == "[REDACTED_CARD]"
    assert "[REDACTED_PHONE]" in nested["metadata"]["note"]


@pytest.mark.asyncio
async def test_otel_distributed_trace_and_intent_outcome_json_logs(
    isolated_memory_store,
    captured_json_logs,
    fresh_tracing,
) -> None:
    """User request -> sub-agent -> tool must share one trace_id and emit intent + outcome JSON logs."""
    stream, _ = captured_json_logs
    compactor = SlidingWindowHistoryCompactor()
    async_mem = AsyncMemoryManager(store=isolated_memory_store, compactor=compactor)
    plugin = ConciergeGovernancePlugin(
        memory_store=isolated_memory_store,
        compactor=compactor,
        async_memory=async_mem,
    )

    fake_agent = SimpleNamespace(name="flight_research_agent", model="gemini-3.8-flash")
    fake_ctx = SimpleNamespace(
        agent_name="flight_research_agent",
        invocation_id="trace-sess-007",
        state={},
    )
    fake_tool = SimpleNamespace(name="search_synthetic_flights")
    tool_args = {
        "origin_iata": "ICN",
        "destination_iata": "NRT",
        "departure_date": "2026-12-28",
    }

    with start_request_span(session_id="trace-sess-007", user_id="user_obs"):
        await plugin.before_agent_callback(agent=fake_agent, callback_context=fake_ctx)  # type: ignore[arg-type]
        await plugin.before_tool_callback(
            tool=fake_tool,  # type: ignore[arg-type]
            tool_args={**tool_args, "guest_email": "private.obs@example.com"},
            tool_context=fake_ctx,  # type: ignore[arg-type]
        )
        result = search_synthetic_flights(**tool_args)
        await plugin.after_tool_callback(
            tool=fake_tool,  # type: ignore[arg-type]
            tool_args=tool_args,
            tool_context=fake_ctx,  # type: ignore[arg-type]
            result=result,
        )
        await plugin.after_agent_callback(agent=fake_agent, callback_context=fake_ctx)  # type: ignore[arg-type]

    # Verify OpenTelemetry span hierarchy and shared trace_id
    spans = tracing_manager.get_recorded_spans()
    spans_by_name = {s.name: s for s in spans}
    assert "concierge.user_request" in spans_by_name
    assert "concierge.agent.flight_research_agent" in spans_by_name
    assert "concierge.tool.search_synthetic_flights" in spans_by_name

    req_span = spans_by_name["concierge.user_request"]
    agent_span = spans_by_name["concierge.agent.flight_research_agent"]
    tool_span = spans_by_name["concierge.tool.search_synthetic_flights"]

    assert req_span.context.trace_id == agent_span.context.trace_id == tool_span.context.trace_id
    assert agent_span.parent is not None
    assert agent_span.parent.span_id == req_span.context.span_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id

    # Verify structured JSON logs contain BOTH intended action and actual outcome with trace_id & PII redaction
    raw_output = stream.getvalue()
    assert "private.obs@example.com" not in raw_output
    records = [json.loads(line) for line in raw_output.splitlines() if line.strip()]
    intent_logs = [r for r in records if r["event"] == "tool_intended_action"]
    outcome_logs = [r for r in records if r["event"] == "tool_actual_outcome"]

    assert len(intent_logs) == 1
    assert len(outcome_logs) == 1
    expected_trace_hex = f"{req_span.context.trace_id:032x}"
    assert intent_logs[0]["trace_id"] == expected_trace_hex
    assert outcome_logs[0]["trace_id"] == expected_trace_hex
    assert intent_logs[0]["agent_name"] == "flight_research_agent"
    assert intent_logs[0]["tool_name"] == "search_synthetic_flights"
    assert intent_logs[0]["data"]["tool_args"]["guest_email"] == "[REDACTED_EMAIL]"
    assert outcome_logs[0]["data"]["outcome_status"] == "success"
    assert outcome_logs[0]["data"]["latency_ms"] >= 0.0

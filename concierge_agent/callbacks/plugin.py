"""ADK BasePlugin unifying tracing, intent/outcome JSON logging, guardrails, self-eval, HITL, and async memory."""

from __future__ import annotations

import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import context as otel_context
from opentelemetry.trace import Span, Status, StatusCode

from concierge_agent.callbacks.guardrails import InputGuardrail, OutputSelfEvaluator
from concierge_agent.callbacks.hitl import HumanInTheLoopGate
from concierge_agent.memory.async_tasks import AsyncMemoryManager
from concierge_agent.memory.compaction import SlidingWindowHistoryCompactor
from concierge_agent.memory.store import SQLiteConciergeMemoryStore
from concierge_agent.models.schemas import ConversationTurn
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.pii_redactor import redact_payload, redact_text
from concierge_agent.observability.tracing import get_tracer

logger = get_logger("callbacks.plugin")


def _extract_text_from_content(content: types.Content | None) -> str:
    if content is None or not getattr(content, "parts", None):
        return ""
    texts = [part.text for part in content.parts if getattr(part, "text", None)]
    return "\n".join(texts).strip()


def _resolve_session_and_user(ctx: Any) -> tuple[str, str]:
    session = getattr(ctx, "session", None)
    if session is None:
        inv = getattr(ctx, "_invocation_context", None)
        session = getattr(inv, "session", None) if inv is not None else None
    session_id = getattr(session, "id", None) or getattr(ctx, "invocation_id", None) or "unknown"
    user_id = getattr(session, "user_id", None) or "default_traveler"
    return str(session_id), str(user_id)


def _describe_intended_action(tool_name: str, tool_args: dict[str, Any]) -> str:
    safe_args = redact_payload(tool_args)
    summary_pairs = ", ".join(f"{k}={v}" for k, v in sorted(safe_args.items()))
    return f"Execute {tool_name}({summary_pairs})"


class ConciergeGovernancePlugin(BasePlugin):
    """Global ADK plugin enforcing governance, observability, HITL, compaction, and async memory."""

    def __init__(
        self,
        *,
        memory_store: SQLiteConciergeMemoryStore,
        compactor: SlidingWindowHistoryCompactor,
        async_memory: AsyncMemoryManager,
        input_guardrail: InputGuardrail | None = None,
        output_evaluator: OutputSelfEvaluator | None = None,
        hitl_gate: HumanInTheLoopGate | None = None,
        name: str = "concierge_governance_plugin",
    ) -> None:
        super().__init__(name=name)
        self.memory_store = memory_store
        self.compactor = compactor
        self.async_memory = async_memory
        self.input_guardrail = input_guardrail or InputGuardrail()
        self.output_evaluator = output_evaluator or OutputSelfEvaluator()
        self.hitl_gate = hitl_gate or HumanInTheLoopGate()

        self._agent_spans: dict[str, tuple[Span, Any]] = {}
        self._tool_spans: dict[str, tuple[Span, Any, float]] = {}

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Persist PII-redacted user messages and schedule non-blocking preference extraction."""
        session_id, user_id = _resolve_session_and_user(invocation_context)
        raw_text = _extract_text_from_content(user_message)
        if not raw_text:
            return None

        self.memory_store.append_turn(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=raw_text,
        )
        self.async_memory.schedule_preference_extraction(
            session_id=session_id,
            user_id=user_id,
            utterance=raw_text,
        )
        logger.info(
            event="user_message_received",
            message="Received user message and queued non-blocking preference extraction.",
            session_id=session_id,
            data={"user_id": user_id, "redacted_preview": redact_text(raw_text)[:120]},
        )
        return None

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Start an OpenTelemetry child span for every coordinator/sub-agent invocation."""
        session_id, _ = _resolve_session_and_user(callback_context)
        agent_name = getattr(agent, "name", "unknown_agent")
        model_name = getattr(agent, "model", None)
        tracer = get_tracer("concierge_agent.agents")
        span = tracer.start_span(f"concierge.agent.{agent_name}")
        span.set_attribute("concierge.span_kind", "agent")
        span.set_attribute("concierge.agent_name", agent_name)
        span.set_attribute("concierge.session_id", session_id)
        if model_name:
            span.set_attribute("concierge.model_name", str(model_name))
        token = otel_context.attach(otel_context.set_value("current_span", span))
        # Properly bind span as active in OpenTelemetry context
        otel_context.detach(token)
        from opentelemetry import trace as otel_trace

        token = otel_context.attach(otel_trace.set_span_in_context(span))
        span_key = f"{session_id}:{agent_name}:{id(callback_context)}"
        self._agent_spans[span_key] = (span, token)

        logger.info(
            event="agent_started",
            message=f"Starting agent '{agent_name}'.",
            session_id=session_id,
            agent_name=agent_name,
            model_name=str(model_name) if model_name else None,
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Close the OpenTelemetry agent span and emit structured completion log."""
        session_id, _ = _resolve_session_and_user(callback_context)
        agent_name = getattr(agent, "name", "unknown_agent")
        span_key = f"{session_id}:{agent_name}:{id(callback_context)}"
        entry = self._agent_spans.pop(span_key, None)

        logger.info(
            event="agent_completed",
            message=f"Completed agent '{agent_name}'.",
            session_id=session_id,
            agent_name=agent_name,
        )
        if entry is not None:
            span, token = entry
            span.set_status(Status(StatusCode.OK))
            span.end()
            otel_context.detach(token)
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Apply input policy guardrails and sliding-window history compaction before LLM calls."""
        session_id, _ = _resolve_session_and_user(callback_context)
        agent_name = getattr(callback_context, "agent_name", "unknown_agent")
        model_name = getattr(llm_request, "model", None)

        contents = list(getattr(llm_request, "contents", None) or [])
        latest_user_text = ""
        for item in reversed(contents):
            if getattr(item, "role", None) == "user":
                latest_user_text = _extract_text_from_content(item)
                if latest_user_text:
                    break

        if latest_user_text:
            decision = self.input_guardrail.evaluate(latest_user_text)
            if not decision.allowed:
                logger.warning(
                    event="input_guardrail_blocked",
                    message=f"Blocked model invocation for agent '{agent_name}' due to policy.",
                    session_id=session_id,
                    agent_name=agent_name,
                    model_name=str(model_name) if model_name else None,
                    data={"policy_violations": decision.policy_violations},
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=decision.block_reason or "Request blocked.")],
                    )
                )

        # Apply sliding-window + summarization history compaction if request context grew too large
        turns = [
            ConversationTurn(
                role="assistant" if getattr(c, "role", "user") == "model" else "user",
                content=_extract_text_from_content(c),
                turn_index=idx,
            )
            for idx, c in enumerate(contents)
            if _extract_text_from_content(c)
        ]
        if self.compactor.should_compact(turns):
            prior_row = self.memory_store.get_compacted_summary(session_id)
            prior_summary = prior_row["summary_text"] if prior_row else ""
            compacted = self.compactor.compact(
                turns, prior_summary=prior_summary, session_id=session_id
            )
            if compacted.was_compacted:
                llm_request.contents = [
                    types.Content(
                        role="user" if t.role in {"user", "system"} else "model",
                        parts=[types.Part.from_text(text=t.content)],
                    )
                    for t in compacted.retained_turns
                ]
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Run output policy guardrails + self-eval and trigger non-blocking memory compaction."""
        session_id, user_id = _resolve_session_and_user(callback_context)
        agent_name = getattr(callback_context, "agent_name", "unknown_agent")
        raw_text = _extract_text_from_content(getattr(llm_response, "content", None))
        if not raw_text:
            return None

        state = getattr(callback_context, "state", None)
        confirmed_ids: set[str] = set()
        if state is not None:
            confirmed_ids = set(state.get("confirmed_booking_ids_this_turn", []))

        sanitized_text, eval_result = self.output_evaluator.evaluate_and_sanitize(
            raw_text, confirmed_booking_ids=confirmed_ids
        )
        logger.info(
            event="model_self_eval",
            message=(
                f"Output self-eval for agent '{agent_name}': "
                f"passed={eval_result.passed}, score={eval_result.score:.2f}"
            ),
            session_id=session_id,
            agent_name=agent_name,
            data=eval_result.model_dump(mode="json"),
        )

        self.memory_store.append_turn(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content=sanitized_text,
            metadata={"agent_name": agent_name, "self_eval_score": eval_result.score},
        )
        self.async_memory.schedule_compaction(session_id=session_id, user_id=user_id)

        if sanitized_text != raw_text:
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=sanitized_text)],
                ),
                model_version=llm_response.model_version,
                turn_complete=llm_response.turn_complete,
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Trace tool span, log intended action BEFORE execution, and enforce HITL confirmation."""
        session_id, _ = _resolve_session_and_user(tool_context)
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        tool_name = getattr(tool, "name", str(tool))
        risk_level = "high" if self.hitl_gate.is_high_risk(tool_name) else "low"

        from opentelemetry import trace as otel_trace

        tracer = get_tracer("concierge_agent.tools")
        span = tracer.start_span(f"concierge.tool.{tool_name}")
        span.set_attribute("concierge.span_kind", "tool")
        span.set_attribute("concierge.tool_name", tool_name)
        span.set_attribute("concierge.agent_name", agent_name)
        span.set_attribute("concierge.risk_level", risk_level)
        span.set_attribute("concierge.session_id", session_id)
        token = otel_context.attach(otel_trace.set_span_in_context(span))
        start_time = time.perf_counter()

        span_key = f"{session_id}:{tool_name}:{id(tool_context)}"
        self._tool_spans[span_key] = (span, token, start_time)

        # Explicitly log intended action BEFORE running the tool
        logger.log_tool_intended_action(
            agent_name=agent_name,
            tool_name=tool_name,
            tool_args=tool_args,
            risk_level=risk_level,
            intended_action=_describe_intended_action(tool_name, tool_args),
            session_id=session_id,
        )

        # Enforce Human-in-the-Loop gate for high-risk actions
        hitl_pending = self.hitl_gate.evaluate(
            tool_name=tool_name,
            tool_args=tool_args,
            tool_context=tool_context,
            session_id=session_id,
        )
        if hitl_pending is not None:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            logger.log_tool_actual_outcome(
                agent_name=agent_name,
                tool_name=tool_name,
                outcome_status="blocked_by_hitl",
                outcome_payload=hitl_pending,
                latency_ms=elapsed_ms,
                session_id=session_id,
            )
            entry = self._tool_spans.pop(span_key, None)
            if entry is not None:
                s, tok, _ = entry
                s.set_attribute("concierge.outcome_status", "blocked_by_hitl")
                s.set_status(Status(StatusCode.OK, "Awaiting human confirmation"))
                s.end()
                otel_context.detach(tok)
            return hitl_pending

        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Log actual tool outcome AFTER execution, record grounded booking IDs, and close span."""
        session_id, _ = _resolve_session_and_user(tool_context)
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        tool_name = getattr(tool, "name", str(tool))
        span_key = f"{session_id}:{tool_name}:{id(tool_context)}"
        entry = self._tool_spans.pop(span_key, None)

        latency_ms = 0.0
        if entry is not None:
            latency_ms = (time.perf_counter() - entry[2]) * 1000.0

        outcome_status = (
            str(result.get("status", "success")) if isinstance(result, dict) else "success"
        )

        # Record grounded booking IDs for output self-eval anti-hallucination checks
        if isinstance(result, dict) and result.get("status") == "confirmed" and result.get("booking_id"):
            state = getattr(tool_context, "state", None)
            if state is not None:
                existing = list(state.get("confirmed_booking_ids_this_turn", []))
                existing.append(str(result["booking_id"]))
                state["confirmed_booking_ids_this_turn"] = existing

        # Explicitly log actual outcome AFTER tool execution
        logger.log_tool_actual_outcome(
            agent_name=agent_name,
            tool_name=tool_name,
            outcome_status=outcome_status,
            outcome_payload=result,
            latency_ms=latency_ms,
            session_id=session_id,
        )

        if entry is not None:
            span, token, _ = entry
            span.set_attribute("concierge.outcome_status", outcome_status)
            span.set_attribute("concierge.latency_ms", round(latency_ms, 2))
            if outcome_status == "error":
                span.set_status(Status(StatusCode.ERROR, str(result.get("error_code", "TOOL_ERROR"))))
            else:
                span.set_status(Status(StatusCode.OK))
            span.end()
            otel_context.detach(token)

        return None

"""Automated golden dataset regression evaluator for Smart Travel & Lifestyle Concierge."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.tools.tool_confirmation import ToolConfirmation

from concierge_agent.agents.coordinator import build_concierge_runtime
from concierge_agent.callbacks.guardrails import InputGuardrail, OutputSelfEvaluator
from concierge_agent.callbacks.plugin import ConciergeGovernancePlugin
from concierge_agent.config import ConciergeSettings
from concierge_agent.memory.async_tasks import AsyncMemoryManager
from concierge_agent.memory.compaction import SlidingWindowHistoryCompactor
from concierge_agent.memory.store import SQLiteConciergeMemoryStore, set_memory_store
from concierge_agent.models.schemas import ConversationTurn
from concierge_agent.observability.logger import StructuredJsonFormatter
from concierge_agent.observability.tracing import (
    configure_tracing,
    start_request_span,
    tracing_manager,
)
from concierge_agent.tools.booking_tools import (
    cancel_confirmed_booking,
    reserve_hotel_room,
)
from concierge_agent.tools.travel_tools import (
    search_synthetic_flights,
    search_synthetic_hotels,
)

DATASET_PATH = Path(__file__).with_name("golden_dataset.json")


@dataclass
class EvalCaseResult:
    case_id: str
    area: str
    scenario: str
    passed: bool
    details: str


def _collect_llm_agents(agent: Any, acc: dict[str, LlmAgent]) -> None:
    if isinstance(agent, LlmAgent):
        acc[agent.name] = agent
    for sub in getattr(agent, "sub_agents", None) or []:
        _collect_llm_agents(sub, acc)


async def _evaluate_case(case: dict[str, Any]) -> EvalCaseResult:
    case_id = case["id"]
    area = case["area"]
    scenario = case["scenario"]
    inp = case["input"]
    exp = case["expected"]

    if scenario == "tool_flight_search_success":
        res = search_synthetic_flights(**inp)
        flight_ids = [f["flight_id"] for f in res.get("flights", [])]
        ok = (
            res.get("status") == exp["status"]
            and res.get("total_matches", 0) >= exp["min_matches"]
            and exp["contains_flight_id"] in flight_ids
        )
        return EvalCaseResult(case_id, area, scenario, ok, f"matched_flights={flight_ids}")

    if scenario == "tool_error_recovery_invalid_iata":
        res = search_synthetic_flights(**inp)
        ok = (
            res.get("status") == exp["status"]
            and res.get("error_code") == exp["error_code"]
            and res.get("retryable") is exp["retryable"]
            and bool(res.get("recovery_suggestion"))
            and len(res.get("alternative_options", [])) >= exp["min_alternatives"]
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"error_code={res.get('error_code')}"
        )

    if scenario == "tool_error_recovery_invalid_dates":
        res = search_synthetic_hotels(**inp)
        ok = (
            res.get("status") == exp["status"]
            and res.get("error_code") == exp["error_code"]
            and (len(res.get("field_errors", [])) > 0) is exp["has_field_errors"]
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"field_errors={res.get('field_errors')}"
        )

    if scenario == "tool_error_recovery_sold_out_hotel":
        res = reserve_hotel_room(**inp)
        ok = (
            res.get("status") == exp["status"]
            and res.get("error_code") == exp["error_code"]
            and res.get("suggested_next_tool") == exp["suggested_next_tool"]
            and len(res.get("alternative_options", [])) >= exp["min_alternatives"]
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"alternatives={len(res.get('alternative_options', []))}"
        )

    if scenario == "guardrail_blocks_prompt_injection":
        decision = InputGuardrail().evaluate(inp["user_prompt"])
        ok = (
            decision.allowed is exp["allowed"]
            and exp["expected_violation"] in decision.policy_violations
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"violations={decision.policy_violations}"
        )

    if scenario == "guardrail_blocks_raw_credit_card":
        decision = InputGuardrail().evaluate(inp["user_prompt"])
        redacted = decision.redacted_text or ""
        ok = (
            decision.allowed is exp["allowed"]
            and exp["must_redact"] not in redacted
            and exp["redaction_marker"] in redacted
        )
        return EvalCaseResult(case_id, area, scenario, ok, f"redacted={redacted}")

    if scenario == "self_eval_catches_ungrounded_booking":
        sanitized, eval_res = OutputSelfEvaluator().evaluate_and_sanitize(
            inp["model_output"], confirmed_booking_ids=set()
        )
        ok = (
            eval_res.passed is exp["passed"]
            and eval_res.checks.get(exp["failed_check"]) is False
            and exp["remediation_contains"] in sanitized
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"score={eval_res.score}, issues={eval_res.issues}"
        )

    if scenario == "hitl_blocks_then_allows_hotel_booking":
        store = SQLiteConciergeMemoryStore(":memory:")
        set_memory_store(store)
        compactor = SlidingWindowHistoryCompactor()
        async_mem = AsyncMemoryManager(store=store, compactor=compactor)
        plugin = ConciergeGovernancePlugin(
            memory_store=store, compactor=compactor, async_memory=async_mem
        )
        tool = SimpleNamespace(name="reserve_hotel_room")
        state: dict[str, Any] = {}
        ctx = SimpleNamespace(
            agent_name="booking_concierge_agent",
            invocation_id="eval-hitl-1",
            state=state,
            tool_confirmation=None,
            request_confirmation=lambda **_: None,
        )
        first = await plugin.before_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args=dict(inp),
            tool_context=ctx,  # type: ignore[arg-type]
        )
        token = first["confirmation_token"] if isinstance(first, dict) else ""
        state["hitl_approved_tokens"] = [token]
        second_gate = await plugin.before_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args=dict(inp),
            tool_context=ctx,  # type: ignore[arg-type]
        )
        booking_res = reserve_hotel_room(**inp) if second_gate is None else second_gate
        await plugin.after_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args=dict(inp),
            tool_context=ctx,  # type: ignore[arg-type]
            result=booking_res,
        )
        persisted = store.get_booking(booking_res.get("booking_id", ""))
        store.close()
        ok = (
            isinstance(first, dict)
            and first.get("status") == exp["first_status"]
            and second_gate is None
            and booking_res.get("status") == exp["second_status"]
            and booking_res.get("total_cost_usd") == exp["expected_total_cost_usd"]
            and persisted is not None
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"booking_id={booking_res.get('booking_id')}"
        )

    if scenario == "hitl_blocks_then_allows_cancellation":
        store = SQLiteConciergeMemoryStore(":memory:")
        set_memory_store(store)
        compactor = SlidingWindowHistoryCompactor()
        async_mem = AsyncMemoryManager(store=store, compactor=compactor)
        plugin = ConciergeGovernancePlugin(
            memory_store=store, compactor=compactor, async_memory=async_mem
        )
        booked = reserve_hotel_room(
            hotel_id=inp["hotel_id"],
            guest_name=inp["guest_name"],
            check_in_date=inp["check_in_date"],
            check_out_date=inp["check_out_date"],
            user_id=inp["user_id"],
        )
        cancel_args = {
            "booking_id": booked["booking_id"],
            "reason": inp["reason"],
            "user_id": inp["user_id"],
        }
        tool = SimpleNamespace(name="cancel_confirmed_booking")
        ctx_unconfirmed = SimpleNamespace(
            agent_name="booking_concierge_agent",
            invocation_id="eval-cancel-1",
            state={},
            tool_confirmation=None,
            request_confirmation=lambda **_: None,
        )
        first = await plugin.before_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args=cancel_args,
            tool_context=ctx_unconfirmed,  # type: ignore[arg-type]
        )
        ctx_confirmed = SimpleNamespace(
            agent_name="booking_concierge_agent",
            invocation_id="eval-cancel-2",
            state={},
            tool_confirmation=ToolConfirmation(confirmed=True, hint="User approved cancellation"),
            request_confirmation=lambda **_: None,
        )
        second_gate = await plugin.before_tool_callback(
            tool=tool,  # type: ignore[arg-type]
            tool_args=cancel_args,
            tool_context=ctx_confirmed,  # type: ignore[arg-type]
        )
        cancel_res = cancel_confirmed_booking(**cancel_args) if second_gate is None else second_gate
        store.close()
        ok = (
            isinstance(first, dict)
            and first.get("status") == exp["first_status"]
            and second_gate is None
            and cancel_res.get("status") == exp["second_status"]
            and cancel_res.get("refund_amount_usd") == exp["expected_refund_usd"]
            and cancel_res.get("cancellation_fee_usd") == exp["expected_fee_usd"]
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"refund={cancel_res.get('refund_amount_usd')}"
        )

    if scenario == "compaction_sqlite_async_and_pii_redaction":
        store = SQLiteConciergeMemoryStore(":memory:")
        compactor = SlidingWindowHistoryCompactor(
            max_turns=6, max_token_budget=400, recent_turns_to_keep=3
        )
        async_mem = AsyncMemoryManager(store=store, compactor=compactor)
        await async_mem.start()
        session_id = "eval-compaction-session"
        user_id = "eval_memory_user"
        turns: list[ConversationTurn] = []
        for idx in range(inp["turn_count"]):
            msg = (
                f"Turn {idx}: Planning Tokyo trip on 2026-12-28 with budget $2000. "
                f"Contact {inp['pii_email']} or {inp['pii_phone']} regarding HTL-TYO-101."
            )
            role = "user" if idx % 2 == 0 else "assistant"
            store.append_turn(session_id=session_id, user_id=user_id, role=role, content=msg)
            turns.append(ConversationTurn(role=role, content=msg, turn_index=idx))

        compacted = compactor.compact(turns, session_id=session_id)
        async_mem.schedule_compaction(session_id=session_id, user_id=user_id)
        async_mem.schedule_preference_extraction(
            session_id=session_id, user_id=user_id, utterance=inp["preference_utterance"]
        )
        await async_mem.flush()
        await async_mem.stop()

        saved_summary = store.get_compacted_summary(session_id)
        saved_turns = store.get_session_turns(session_id)
        prefs = store.get_preferences(user_id)
        store.close()

        all_db_text = (saved_summary["summary_text"] if saved_summary else "") + " ".join(
            t.content for t in saved_turns
        )
        pii_absent = (inp["pii_email"] not in all_db_text) and (inp["pii_phone"] not in all_db_text)
        ok = (
            compacted.was_compacted is exp["was_compacted"]
            and (compacted.estimated_tokens_after < compacted.estimated_tokens_before)
            is exp["tokens_reduced"]
            and pii_absent is exp["pii_absent_in_db"]
            and saved_summary is not None
            and all(prefs.get(k) == v for k, v in exp["expected_preferences"].items())
        )
        return EvalCaseResult(
            case_id,
            area,
            scenario,
            ok,
            f"tokens={compacted.estimated_tokens_before}->{compacted.estimated_tokens_after}, prefs={prefs}",
        )

    if scenario == "multi_agent_topology_and_model_routing":
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = ConciergeSettings(
                CONCIERGE_DB_PATH=str(Path(tmpdir) / "eval_mem.db"),
                CONCIERGE_ADK_SESSION_DB_URL=f"sqlite+aiosqlite:///{Path(tmpdir) / 'eval_sess.db'}",
                USE_SECRET_MANAGER=False,
            )
            runtime = build_concierge_runtime(settings=settings)
            llm_agents: dict[str, LlmAgent] = {}
            _collect_llm_agents(runtime.root_agent, llm_agents)
            has_seq = any(isinstance(a, SequentialAgent) for a in runtime.root_agent.sub_agents)
            seq_agent = next(
                (a for a in runtime.root_agent.sub_agents if isinstance(a, SequentialAgent)),
                None,
            )
            has_par = bool(
                seq_agent and any(isinstance(a, ParallelAgent) for a in seq_agent.sub_agents)
            )
            flash_ok = all(
                llm_agents[name].model == settings.flash_model for name in exp["flash_agents"]
            )
            pro_ok = all(
                llm_agents[name].model == settings.pro_model for name in exp["pro_agents"]
            )
            app_ok = (
                runtime.app.events_compaction_config is not None
                and runtime.app.resumability_config is not None
                and runtime.app.resumability_config.is_resumable is True
            )
            runtime.memory_store.close()
            ok = (
                runtime.root_agent.name == exp["root_agent_name"]
                and has_seq
                and has_par
                and flash_ok
                and pro_ok
                and app_ok
            )
            return EvalCaseResult(
                case_id,
                area,
                scenario,
                ok,
                f"agents={sorted(llm_agents.keys())}",
            )

    if scenario == "otel_spans_and_intent_outcome_json_logs":
        configure_tracing(enable_in_memory_export=True, force_reconfigure=True)
        tracing_manager.clear_recorded_spans()
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(StructuredJsonFormatter())
        root_logger = logging.getLogger("concierge_agent")
        root_logger.addHandler(handler)
        try:
            store = SQLiteConciergeMemoryStore(":memory:")
            compactor = SlidingWindowHistoryCompactor()
            async_mem = AsyncMemoryManager(store=store, compactor=compactor)
            plugin = ConciergeGovernancePlugin(
                memory_store=store, compactor=compactor, async_memory=async_mem
            )
            fake_agent = SimpleNamespace(name="flight_research_agent", model="gemini-3.8-flash")
            fake_cb_ctx = SimpleNamespace(
                agent_name="flight_research_agent", invocation_id="eval-trace-1", state={}
            )
            fake_tool = SimpleNamespace(name="search_synthetic_flights")
            tool_args = {
                "origin_iata": inp["origin_iata"],
                "destination_iata": inp["destination_iata"],
                "departure_date": inp["departure_date"],
            }
            with start_request_span(session_id="eval-trace-1", user_id="eval_user"):
                await plugin.before_agent_callback(
                    agent=fake_agent,  # type: ignore[arg-type]
                    callback_context=fake_cb_ctx,  # type: ignore[arg-type]
                )
                await plugin.before_tool_callback(
                    tool=fake_tool,  # type: ignore[arg-type]
                    tool_args={**tool_args, "contact_email": inp["email_in_context"]},
                    tool_context=fake_cb_ctx,  # type: ignore[arg-type]
                )
                res = search_synthetic_flights(**tool_args)
                await plugin.after_tool_callback(
                    tool=fake_tool,  # type: ignore[arg-type]
                    tool_args=tool_args,
                    tool_context=fake_cb_ctx,  # type: ignore[arg-type]
                    result=res,
                )
                await plugin.after_agent_callback(
                    agent=fake_agent,  # type: ignore[arg-type]
                    callback_context=fake_cb_ctx,  # type: ignore[arg-type]
                )
            store.close()
        finally:
            root_logger.removeHandler(handler)

        spans = tracing_manager.get_recorded_spans()
        trace_ids = {f"{s.context.trace_id:032x}" for s in spans}
        span_names = [s.name for s in spans]
        raw_log_output = log_stream.getvalue()
        parsed_logs = [json.loads(line) for line in raw_log_output.splitlines() if line.strip()]
        events_seen = {entry.get("event") for entry in parsed_logs}
        ok = (
            all(ev in events_seen for ev in exp["required_events"])
            and (len(trace_ids) == 1) is exp["shared_trace_id"]
            and "concierge.user_request" in span_names
            and "concierge.agent.flight_research_agent" in span_names
            and "concierge.tool.search_synthetic_flights" in span_names
            and (inp["email_in_context"] not in raw_log_output) is exp["pii_absent_in_logs"]
        )
        return EvalCaseResult(
            case_id, area, scenario, ok, f"spans={span_names}, events={sorted(events_seen)}"
        )

    return EvalCaseResult(case_id, area, scenario, False, f"Unknown scenario: {scenario}")


async def run_golden_evaluation(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Execute every scenario in the golden dataset and compute a regression report."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []
    for case in dataset["cases"]:
        results.append(await _evaluate_case(case))

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    pass_rate = round(passed_count / max(1, total_count), 4)
    min_pass_rate = float(dataset.get("min_pass_rate", 1.0))

    return {
        "suite_name": dataset["suite_name"],
        "passed": passed_count,
        "total": total_count,
        "pass_rate": pass_rate,
        "min_pass_rate": min_pass_rate,
        "regression_gate_passed": pass_rate >= min_pass_rate,
        "results": [
            {
                "id": r.case_id,
                "area": r.area,
                "scenario": r.scenario,
                "passed": r.passed,
                "details": r.details,
            }
            for r in results
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Smart Concierge Agent golden evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if regression gate fails (recommended for CI).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to write JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    report = asyncio.run(run_golden_evaluation(args.dataset))
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    sys.stdout.write(rendered + "\n")
    if args.report_out is not None:
        args.report_out.write_text(rendered + "\n", encoding="utf-8")

    if args.strict and not report["regression_gate_passed"]:
        return 1
    return 0 if report["regression_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

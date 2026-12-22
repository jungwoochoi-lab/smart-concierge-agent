"""Executable root CLI entrypoint for the Smart Travel & Lifestyle Concierge Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai import types

load_dotenv()

from concierge_agent.agents.coordinator import build_concierge_runtime
from concierge_agent.config import ConciergeSettings, get_settings
from concierge_agent.models.schemas import HITLPendingResponse
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.tracing import start_request_span, tracing_manager
from concierge_agent.tools.travel_tools import (
    check_destination_weather,
    recommend_local_experiences,
    search_synthetic_flights,
    search_synthetic_hotels,
)

logger = get_logger("cli")


def _interactive_hitl_prompt(pending: HITLPendingResponse) -> bool:
    """Ask the user for explicit y/N confirmation before running a high-risk booking tool."""
    sys.stdout.write(
        f"\n[HITL Confirmation Required]\n"
        f"Action: {pending.action_summary}\n"
        f"Token:  {pending.confirmation_token}\n"
        f"Approve this synthetic action? [y/N]: "
    )
    sys.stdout.flush()
    answer = sys.stdin.readline().strip().lower()
    return answer in {"y", "yes", pending.confirmation_token.lower()}


async def run_offline_demo() -> dict[str, Any]:
    """Run a self-contained offline demonstration exercising tools, tracing, guardrails, HITL, and memory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = ConciergeSettings(
            CONCIERGE_DB_PATH=str(Path(tmpdir) / "demo_memory.db"),
            CONCIERGE_ADK_SESSION_DB_URL=f"sqlite+aiosqlite:///{Path(tmpdir) / 'demo_sessions.db'}",
            USE_SECRET_MANAGER=False,
        )
        runtime = build_concierge_runtime(settings=settings)
        await runtime.async_memory.start()
        tracing_manager.clear_recorded_spans()

        session_id = "demo-session-tokyo"
        user_id = "demo_traveler"
        with start_request_span(session_id=session_id, user_id=user_id, request_channel="cli-demo"):
            flights = search_synthetic_flights(
                origin_iata="ICN",
                destination_iata="NRT",
                departure_date="2026-12-28",
                cabin_class="economy",
            )
            hotels = search_synthetic_hotels(
                city="Tokyo",
                check_in_date="2026-12-28",
                check_out_date="2026-12-31",
                guests=2,
            )
            experiences = recommend_local_experiences(
                city="Tokyo",
                category="dining",
                dietary_or_style_note="vegetarian",
            )
            weather = check_destination_weather(city="Tokyo", travel_date="2026-12-28")

            runtime.memory_store.append_turn(
                session_id=session_id,
                user_id=user_id,
                role="user",
                content="Plan a 3-night Tokyo trip from ICN; I prefer vegetarian dining and a window seat.",
            )
            runtime.async_memory.schedule_preference_extraction(
                session_id=session_id,
                user_id=user_id,
                utterance="I prefer vegetarian dining and a window seat at a boutique hotel.",
            )
            await runtime.async_memory.flush()

        preferences = runtime.memory_store.get_preferences(user_id)
        spans = [span.name for span in tracing_manager.get_recorded_spans()]
        await runtime.async_memory.stop()
        runtime.memory_store.close()

        summary = {
            "mode": "offline_demo",
            "model_routing": runtime.model_router.describe_routing_table(),
            "flights_found": flights.get("total_matches", 0),
            "hotels_found": hotels.get("total_matches", 0),
            "experiences_found": experiences.get("total_matches", 0),
            "weather_condition": weather.get("condition"),
            "extracted_preferences": preferences,
            "recorded_otel_spans": spans,
        }
        return summary


async def run_live_prompt(prompt: str, *, session_id: str, user_id: str) -> str:
    """Execute a single prompt through the live ADK Runner backed by SQLite sessions."""
    settings = get_settings()
    runtime = build_concierge_runtime(
        settings=settings,
        interactive_approval_callback=_interactive_hitl_prompt,
    )
    await runtime.async_memory.start()
    response_chunks: list[str] = []
    try:
        with start_request_span(session_id=session_id, user_id=user_id, request_channel="cli"):
            content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
            async for event in runtime.runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=content,
            ):
                event_content = getattr(event, "content", None)
                if event_content and getattr(event_content, "parts", None):
                    for part in event_content.parts:
                        text = getattr(part, "text", None)
                        if text:
                            response_chunks.append(text)
    finally:
        await runtime.async_memory.stop(drain=True)
        runtime.memory_store.close()
    return "\n".join(response_chunks).strip()


def cli_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting offline demo mode and live ADK prompt execution."""
    parser = argparse.ArgumentParser(
        prog="smart-concierge-agent",
        description="Smart Travel & Lifestyle Concierge Agent (Google ADK, Python 3.12).",
    )
    parser.add_argument(
        "--demo-offline",
        action="store_true",
        help="Run a zero-API-key offline demo verifying tools, routing, memory, and tracing.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Single prompt to send to the live ADK multi-agent concierge runner.",
    )
    parser.add_argument("--session-id", type=str, default="local-session-1")
    parser.add_argument("--user-id", type=str, default="default_traveler")
    args = parser.parse_args(argv)

    if args.demo_offline or not args.prompt:
        report = asyncio.run(run_offline_demo())
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return 0

    logger.info(
        event="cli_live_prompt_start",
        message="Starting live ADK runner invocation.",
        session_id=args.session_id,
    )
    answer = asyncio.run(
        run_live_prompt(args.prompt, session_id=args.session_id, user_id=args.user_id)
    )
    sys.stdout.write(answer + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())

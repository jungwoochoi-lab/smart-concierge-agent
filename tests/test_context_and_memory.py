"""Area 2 tests: System constitution, history compaction, SQLite persistence, and async memory."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from concierge_agent.memory import (
    AsyncMemoryManager,
    SlidingWindowHistoryCompactor,
    SQLiteConciergeMemoryStore,
    create_adk_session_service,
)
from concierge_agent.models.schemas import ConversationTurn
from concierge_agent.prompts import CONCIERGE_CONSTITUTION


def test_constitution_contains_persona_domain_safety_hitl_and_recovery_sections() -> None:
    """System instruction ('constitution') must cover persona, domain rules, safety, HITL, and errors."""
    text = CONCIERGE_CONSTITUTION.lower()
    assert "persona" in text
    assert "synthetic" in text
    assert "human-in-the-loop" in text
    assert "never ask for, repeat, or store raw credit card" in text
    assert "prompt injection" in text
    assert "recovery_suggestion" in text


def test_sliding_window_compactor_reduces_context_and_redacts_pii() -> None:
    """Compactor must condense older turns when exceeding budget while retaining recent turns."""
    compactor = SlidingWindowHistoryCompactor(
        max_turns=6, max_token_budget=250, recent_turns_to_keep=3
    )
    turns = [
        ConversationTurn(
            role="user" if i % 2 == 0 else "assistant",
            content=(
                f"Turn {i}: Planning Tokyo trip ICN->NRT on 2026-12-28 with $2200 budget, "
                f"contact traveler{i}@example.com or 010-1234-5678 for hotel HTL-TYO-101."
            ),
            turn_index=i,
        )
        for i in range(10)
    ]

    result = compactor.compact(turns, session_id="sess-compact-1")
    assert result.was_compacted is True
    assert result.original_turn_count == 10
    assert result.compacted_turn_count == 4  # 1 summary turn + 3 retained recent turns
    assert result.estimated_tokens_after < result.estimated_tokens_before
    assert "Tokyo" in result.summary or "ICN" in result.summary
    assert "@example.com" not in result.summary
    assert "010-1234-5678" not in result.summary
    for turn in result.retained_turns:
        assert "@example.com" not in turn.content


def test_sqlite_persistent_store_survives_restart_and_supports_search(tmp_path: Path) -> None:
    """SQLite store must persist sessions, preferences, bookings, and searchable notes across restarts."""
    db_file = str(tmp_path / "persistent_concierge.db")
    store1 = SQLiteConciergeMemoryStore(db_file)
    store1.append_turn(
        session_id="sess-persist",
        user_id="user_42",
        role="user",
        content="Looking for Tokyo boutique hotels; email secret@example.org",
    )
    store1.upsert_preference("user_42", "dietary", "vegetarian")
    store1.add_memory_note(
        user_id="user_42",
        session_id="sess-persist",
        category="trip_goal",
        content="Autumn Kyoto & Tokyo culinary itinerary with quiet ryokan stay.",
        tags=["tokyo", "culinary", "ryokan"],
    )
    created = store1.create_booking(
        user_id="user_42",
        booking_type="hotel",
        item_id="HTL-TYO-101",
        item_name="Koto Garden Boutique Hotel (Synthetic)",
        traveler_name="Casey Cho",
        start_date="2026-12-28",
        end_date="2026-12-30",
        total_cost_usd=480.0,
        cancellation_policy="Free cancellation",
    )
    store1.close()

    # Re-open from disk to prove durability across process restarts
    store2 = SQLiteConciergeMemoryStore(db_file)
    try:
        turns = store2.get_session_turns("sess-persist")
        assert len(turns) == 1
        assert "secret@example.org" not in turns[0].content
        assert "[REDACTED_EMAIL]" in turns[0].content

        prefs = store2.get_preferences("user_42")
        assert prefs == {"dietary": "vegetarian"}

        notes = store2.search_memory_notes("user_42", "Tokyo culinary")
        assert len(notes) == 1
        assert "culinary" in notes[0]["content"]

        reloaded_booking = store2.get_booking(created["booking_id"])
        assert reloaded_booking is not None
        assert reloaded_booking["total_cost_usd"] == 480.0
    finally:
        store2.close()


@pytest.mark.asyncio
async def test_adk_sqlite_database_session_service_persists_session(tmp_path: Path) -> None:
    """ADK DatabaseSessionService must create and reload session state from SQLite."""
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'adk_sessions.db'}"
    session_service = create_adk_session_service(db_url)
    created = await session_service.create_session(
        app_name="smart_concierge_agent",
        user_id="user_adk",
        session_id="adk-sess-001",
        state={"preferred_city": "Tokyo"},
    )
    assert created.id == "adk-sess-001"

    fetched = await session_service.get_session(
        app_name="smart_concierge_agent",
        user_id="user_adk",
        session_id="adk-sess-001",
    )
    assert fetched is not None
    assert fetched.state["preferred_city"] == "Tokyo"


@pytest.mark.asyncio
async def test_async_memory_manager_is_non_blocking_and_completes_background_work() -> None:
    """Scheduling memory compaction and preference extraction must return immediately without UI blocking."""
    store = SQLiteConciergeMemoryStore(":memory:")
    compactor = SlidingWindowHistoryCompactor(
        max_turns=4, max_token_budget=150, recent_turns_to_keep=2
    )
    # Simulate an expensive 150ms summarization job
    manager = AsyncMemoryManager(
        store=store, compactor=compactor, simulated_work_delay_sec=0.15
    )
    await manager.start()

    session_id = "sess-async-1"
    user_id = "user_async"
    for i in range(6):
        store.append_turn(
            session_id=session_id,
            user_id=user_id,
            role="user" if i % 2 == 0 else "assistant",
            content=f"Message {i}: Looking at Tokyo hotels under $300/night for 2026-12-28.",
        )

    t0 = time.perf_counter()
    manager.schedule_compaction(session_id=session_id, user_id=user_id)
    manager.schedule_preference_extraction(
        session_id=session_id,
        user_id=user_id,
        utterance="I always choose vegetarian meals, an aisle seat, and a boutique hotel.",
    )
    enqueue_elapsed = time.perf_counter() - t0

    # Scheduling two 150ms background jobs must not block the caller (<50ms)
    assert enqueue_elapsed < 0.05

    await manager.flush()
    await manager.stop()

    assert manager.completed_count == 2
    assert manager.failed_count == 0
    summary = store.get_compacted_summary(session_id)
    assert summary is not None
    assert "Tokyo" in summary["summary_text"]

    prefs = store.get_preferences(user_id)
    assert prefs["dietary"] == "vegetarian"
    assert prefs["seat_preference"] == "aisle"
    assert prefs["hotel_style"] == "boutique"
    store.close()

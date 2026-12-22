"""SQLite persistent session/memory store and ADK DatabaseSessionService factory."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from concierge_agent.models.schemas import ConversationTurn
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.pii_redactor import redact_payload, redact_text

logger = get_logger("memory.store")


class SQLiteConciergeMemoryStore:
    """Persistent SQLite storage for sessions, summaries, preferences, memory notes, and bookings.

    All string payloads are automatically passed through the PII redaction layer before
    being committed to disk so sensitive customer data is never stored in cleartext.
    """

    def __init__(self, db_path: str = "data/concierge_memory.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            parent = Path(db_path).parent
            if parent and str(parent) not in {".", ""}:
                parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._conn:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_session_turns_session
                    ON session_turns(session_id, id);

                CREATE TABLE IF NOT EXISTS compacted_summaries (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    compacted_turn_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS traveler_preferences (
                    user_id TEXT NOT NULL,
                    pref_key TEXT NOT NULL,
                    pref_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, pref_key)
                );

                CREATE TABLE IF NOT EXISTS memory_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_notes_user
                    ON memory_notes(user_id, id DESC);

                CREATE TABLE IF NOT EXISTS bookings (
                    booking_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    booking_type TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    traveler_name TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT,
                    total_cost_usd REAL NOT NULL,
                    booking_status TEXT NOT NULL,
                    cancellation_policy TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_bookings_user
                    ON bookings(user_id, created_at DESC);
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Session Turn & Compaction Persistence
    # ------------------------------------------------------------------

    def append_turn(
        self,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist a single PII-redacted conversation turn to SQLite."""
        now = datetime.now(UTC).isoformat()
        safe_content = redact_text(content)
        safe_metadata = redact_payload(metadata or {})
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO session_turns (session_id, user_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_id,
                    role,
                    safe_content,
                    json.dumps(safe_metadata, ensure_ascii=False),
                    now,
                ),
            )
            return int(cursor.lastrowid or 0)

    def get_session_turns(self, session_id: str) -> list[ConversationTurn]:
        """Load persisted turns for a session in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content, metadata_json
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        turns: list[ConversationTurn] = []
        for idx, row in enumerate(rows):
            turns.append(
                ConversationTurn(
                    role=row["role"],
                    content=row["content"],
                    turn_index=idx,
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )
        return turns

    def save_compacted_summary(
        self,
        session_id: str,
        user_id: str,
        summary_text: str,
        compacted_turn_count: int,
    ) -> None:
        """Upsert a PII-redacted compacted summary for a session."""
        now = datetime.now(UTC).isoformat()
        safe_summary = redact_text(summary_text)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO compacted_summaries (
                    session_id, user_id, summary_text, compacted_turn_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary_text = excluded.summary_text,
                    compacted_turn_count = excluded.compacted_turn_count,
                    updated_at = excluded.updated_at
                """,
                (session_id, user_id, safe_summary, compacted_turn_count, now),
            )

    def get_compacted_summary(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve the latest compacted summary for a session if one exists."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT session_id, user_id, summary_text, compacted_turn_count, updated_at
                FROM compacted_summaries
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Traveler Preferences & Searchable Local Memory Notes
    # ------------------------------------------------------------------

    def upsert_preference(self, user_id: str, key: str, value: str) -> tuple[str, bool]:
        """Persist a PII-redacted traveler preference; returns (stored_value, pii_was_redacted)."""
        now = datetime.now(UTC).isoformat()
        safe_value = redact_text(value)
        was_redacted = safe_value != value
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO traveler_preferences (user_id, pref_key, pref_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, pref_key) DO UPDATE SET
                    pref_value = excluded.pref_value,
                    updated_at = excluded.updated_at
                """,
                (user_id, key, safe_value, now),
            )
        return safe_value, was_redacted

    def get_preferences(self, user_id: str) -> dict[str, str]:
        """Return all persisted preferences for a traveler."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT pref_key, pref_value
                FROM traveler_preferences
                WHERE user_id = ?
                ORDER BY pref_key ASC
                """,
                (user_id,),
            ).fetchall()
        return {row["pref_key"]: row["pref_value"] for row in rows}

    def add_memory_note(
        self,
        user_id: str,
        session_id: str,
        category: str,
        content: str,
        tags: list[str] | None = None,
    ) -> int:
        """Save a PII-redacted long-term memory note in the local SQLite store."""
        now = datetime.now(UTC).isoformat()
        safe_content = redact_text(content)
        safe_tags = [redact_text(tag) for tag in (tags or [])]
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO memory_notes (user_id, session_id, category, content, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    session_id,
                    category,
                    safe_content,
                    json.dumps(safe_tags, ensure_ascii=False),
                    now,
                ),
            )
            return int(cursor.lastrowid or 0)

    def search_memory_notes(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search stored memory notes for a traveler using token-overlap relevance scoring."""
        tokens = [tok.lower() for tok in query.split() if len(tok) >= 2]
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, user_id, session_id, category, content, tags_json, created_at
                FROM memory_notes
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 200
                """,
                (user_id,),
            ).fetchall()

        scored: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            tags = json.loads(item.pop("tags_json") or "[]")
            item["tags"] = tags
            haystack = f"{item['category']} {item['content']} {' '.join(tags)}".lower()
            if not tokens:
                scored.append((1, item))
            else:
                score = sum(1 for token in tokens if token in haystack)
                if score > 0:
                    scored.append((score, item))

        scored.sort(key=lambda pair: (pair[0], pair[1]["id"]), reverse=True)
        return [item for _, item in scored[:limit]]

    # ------------------------------------------------------------------
    # Persistent Synthetic Bookings
    # ------------------------------------------------------------------

    def create_booking(
        self,
        *,
        user_id: str,
        booking_type: str,
        item_id: str,
        item_name: str,
        traveler_name: str,
        start_date: str,
        end_date: str | None,
        total_cost_usd: float,
        cancellation_policy: str,
    ) -> dict[str, Any]:
        """Insert a confirmed synthetic booking into SQLite and return the stored row."""
        now = datetime.now(UTC).isoformat()
        prefix = "HTL" if booking_type == "hotel" else "FLT"
        booking_id = f"BK-{prefix}-{uuid.uuid4().hex[:6].upper()}"
        safe_traveler = redact_text(traveler_name)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO bookings (
                    booking_id, user_id, booking_type, item_id, item_name, traveler_name,
                    start_date, end_date, total_cost_usd, booking_status, cancellation_policy,
                    reason, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, '', ?, ?)
                """,
                (
                    booking_id,
                    user_id,
                    booking_type,
                    item_id,
                    item_name,
                    safe_traveler,
                    start_date,
                    end_date,
                    round(float(total_cost_usd), 2),
                    cancellation_policy,
                    now,
                    now,
                ),
            )
        return self.get_booking(booking_id) or {}

    def get_booking(self, booking_id: str) -> dict[str, Any] | None:
        """Fetch a booking by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_bookings(
        self,
        user_id: str,
        *,
        include_cancelled: bool = True,
    ) -> list[dict[str, Any]]:
        """List bookings belonging to a user."""
        with self._lock:
            if include_cancelled:
                rows = self._conn.execute(
                    """
                    SELECT * FROM bookings
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM bookings
                    WHERE user_id = ? AND booking_status != 'cancelled'
                    ORDER BY created_at DESC
                    """,
                    (user_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def cancel_booking(self, booking_id: str, reason: str) -> dict[str, Any] | None:
        """Mark an existing booking as cancelled and persist the redacted reason."""
        now = datetime.now(UTC).isoformat()
        safe_reason = redact_text(reason)
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE bookings
                SET booking_status = 'cancelled', reason = ?, updated_at = ?
                WHERE booking_id = ?
                """,
                (safe_reason, now, booking_id),
            )
        return self.get_booking(booking_id)


_default_store_lock = threading.Lock()
_default_store: SQLiteConciergeMemoryStore | None = None


def get_memory_store(db_path: str | None = None) -> SQLiteConciergeMemoryStore:
    """Return the active SQLiteConciergeMemoryStore singleton (or create one)."""
    global _default_store
    with _default_store_lock:
        if _default_store is None:
            resolved_path = db_path or "data/concierge_memory.db"
            _default_store = SQLiteConciergeMemoryStore(resolved_path)
        return _default_store


def set_memory_store(store: SQLiteConciergeMemoryStore | None) -> None:
    """Override the active memory store (primarily for isolated tests and evals)."""
    global _default_store
    with _default_store_lock:
        _default_store = store


def create_adk_session_service(db_url: str) -> Any:
    """Create a persistent ADK SQLite DatabaseSessionService (with graceful fallback).

    Args:
        db_url: SQLAlchemy async database URL, e.g. ``sqlite+aiosqlite:///data/adk_sessions.db``.

    Returns:
        An ADK ``DatabaseSessionService`` instance connected to SQLite.
    """
    from google.adk.sessions import DatabaseSessionService

    if "sqlite" in db_url and "///" in db_url:
        raw_path = db_url.split("///", maxsplit=1)[1]
        if raw_path and raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        event="adk_session_service_initialized",
        message="Initialized persistent SQLite ADK DatabaseSessionService.",
        data={"db_backend": "sqlite"},
    )
    return DatabaseSessionService(db_url=db_url)

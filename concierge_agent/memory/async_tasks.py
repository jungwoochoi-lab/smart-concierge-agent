"""Non-blocking asyncio background worker for expensive memory compaction and indexing."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

from concierge_agent.memory.compaction import SlidingWindowHistoryCompactor
from concierge_agent.memory.store import SQLiteConciergeMemoryStore
from concierge_agent.models.schemas import ConversationTurn
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.pii_redactor import redact_text

logger = get_logger("memory.async_tasks")

_PREFERENCE_EXTRACTORS: list[tuple[str, re.Pattern[str], str]] = [
    ("dietary", re.compile(r"\b(vegetarian|vegan|gluten[- ]free|halal|kosher)\b", re.I), ""),
    ("seat_preference", re.compile(r"\b(window|aisle)\s+seat\b", re.I), ""),
    ("hotel_style", re.compile(r"\b(boutique|quiet|luxury|budget)\s+hotel\b", re.I), ""),
]


@dataclass(slots=True)
class MemoryJob:
    """Unit of asynchronous background memory work."""

    job_type: str
    session_id: str
    user_id: str
    payload: dict[str, Any] = field(default_factory=dict)


class AsyncMemoryManager:
    """Runs memory summarization, compaction, and preference extraction off the UI hot path.

    Calling ``schedule_*`` returns immediately after placing a job onto an ``asyncio.Queue``;
    a dedicated background ``asyncio.Task`` processes jobs sequentially with error isolation.
    """

    def __init__(
        self,
        store: SQLiteConciergeMemoryStore,
        compactor: SlidingWindowHistoryCompactor,
        *,
        simulated_work_delay_sec: float = 0.0,
    ) -> None:
        self._store = store
        self._compactor = compactor
        self._simulated_work_delay_sec = simulated_work_delay_sec
        self._queue: asyncio.Queue[MemoryJob | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False
        self.queued_count = 0
        self.completed_count = 0
        self.failed_count = 0

    @property
    def is_running(self) -> bool:
        return self._running and self._worker_task is not None and not self._worker_task.done()

    async def start(self) -> None:
        """Start the background asyncio worker task if not already running."""
        if self.is_running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="concierge-memory-worker")
        logger.info(
            event="async_memory_worker_started",
            message="Started non-blocking async memory worker.",
        )

    async def stop(self, *, drain: bool = True) -> None:
        """Gracefully drain pending jobs (optional) and stop the background worker."""
        if not self._running or self._queue is None or self._worker_task is None:
            return
        if drain:
            await self._queue.join()
        self._running = False
        await self._queue.put(None)
        await self._worker_task
        self._worker_task = None
        logger.info(
            event="async_memory_worker_stopped",
            message="Stopped async memory worker cleanly.",
            data={
                "queued_count": self.queued_count,
                "completed_count": self.completed_count,
                "failed_count": self.failed_count,
            },
        )

    async def flush(self) -> None:
        """Wait until all currently queued background memory jobs have completed."""
        if self._queue is not None:
            await self._queue.join()

    def _enqueue_job(self, job: MemoryJob) -> None:
        if self._queue is None or not self.is_running:
            loop = asyncio.get_running_loop()
            self._queue = asyncio.Queue()
            self._running = True
            self._worker_task = loop.create_task(
                self._worker_loop(), name="concierge-memory-worker"
            )
        self._queue.put_nowait(job)
        self.queued_count += 1

    def schedule_compaction(
        self,
        *,
        session_id: str,
        user_id: str,
        turns: list[ConversationTurn] | None = None,
    ) -> None:
        """Schedule non-blocking conversation history compaction in the background."""
        self._enqueue_job(
            MemoryJob(
                job_type="compact_history",
                session_id=session_id,
                user_id=user_id,
                payload={"turns": turns},
            )
        )

    def schedule_memory_note(
        self,
        *,
        session_id: str,
        user_id: str,
        category: str,
        content: str,
        tags: list[str] | None = None,
    ) -> None:
        """Schedule non-blocking PII-redacted long-term memory persistence."""
        self._enqueue_job(
            MemoryJob(
                job_type="store_note",
                session_id=session_id,
                user_id=user_id,
                payload={
                    "category": category,
                    "content": redact_text(content),
                    "tags": tags or [],
                },
            )
        )

    def schedule_preference_extraction(
        self,
        *,
        session_id: str,
        user_id: str,
        utterance: str,
    ) -> None:
        """Schedule non-blocking extraction of durable traveler preferences from an utterance."""
        self._enqueue_job(
            MemoryJob(
                job_type="extract_preferences",
                session_id=session_id,
                user_id=user_id,
                payload={"utterance": redact_text(utterance)},
            )
        )

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            try:
                if self._simulated_work_delay_sec > 0:
                    await asyncio.sleep(self._simulated_work_delay_sec)
                await self._execute_job(job)
                self.completed_count += 1
            except Exception as exc:
                self.failed_count += 1
                logger.error(
                    event="async_memory_job_failed",
                    message=f"Background memory job '{job.job_type}' failed: {exc}",
                    session_id=job.session_id,
                    data={"job_type": job.job_type, "error_type": type(exc).__name__},
                )
            finally:
                self._queue.task_done()

    async def _execute_job(self, job: MemoryJob) -> None:
        if job.job_type == "compact_history":
            turns = job.payload.get("turns") or self._store.get_session_turns(job.session_id)
            prior = self._store.get_compacted_summary(job.session_id)
            prior_summary = prior["summary_text"] if prior else ""
            result = await asyncio.to_thread(
                self._compactor.compact,
                turns,
                prior_summary=prior_summary,
                session_id=job.session_id,
            )
            if result.was_compacted:
                await asyncio.to_thread(
                    self._store.save_compacted_summary,
                    job.session_id,
                    job.user_id,
                    result.summary,
                    result.original_turn_count,
                )
                await asyncio.to_thread(
                    self._store.add_memory_note,
                    job.user_id,
                    job.session_id,
                    "session_summary",
                    result.summary,
                    ["compaction", "summary"],
                )
        elif job.job_type == "store_note":
            await asyncio.to_thread(
                self._store.add_memory_note,
                job.user_id,
                job.session_id,
                str(job.payload.get("category", "general")),
                str(job.payload.get("content", "")),
                list(job.payload.get("tags", [])),
            )
        elif job.job_type == "extract_preferences":
            utterance = str(job.payload.get("utterance", ""))
            extracted: dict[str, str] = {}
            for pref_key, pattern, _ in _PREFERENCE_EXTRACTORS:
                match = pattern.search(utterance)
                if match:
                    extracted[pref_key] = match.group(1).lower()
            for pref_key, pref_val in extracted.items():
                await asyncio.to_thread(
                    self._store.upsert_preference, job.user_id, pref_key, pref_val
                )
            if extracted:
                logger.info(
                    event="async_preferences_extracted",
                    message="Extracted and persisted traveler preferences asynchronously.",
                    session_id=job.session_id,
                    data={"user_id": job.user_id, "preferences": extracted},
                )

"""Shared pytest fixtures for isolated SQLite memory, tracing, and structured JSON log capture."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from typing import Any

import pytest

from concierge_agent.memory.store import SQLiteConciergeMemoryStore, set_memory_store
from concierge_agent.observability.logger import StructuredJsonFormatter
from concierge_agent.observability.tracing import configure_tracing, tracing_manager


@pytest.fixture()
def isolated_memory_store() -> Iterator[SQLiteConciergeMemoryStore]:
    """Provide an isolated in-memory SQLite store bound as the active default store."""
    store = SQLiteConciergeMemoryStore(":memory:")
    set_memory_store(store)
    yield store
    set_memory_store(None)
    store.close()


@pytest.fixture()
def captured_json_logs() -> Iterator[tuple[io.StringIO, list[dict[str, Any]]]]:
    """Attach an in-memory JSON log handler to `concierge_agent` and parse emitted records."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    root_logger = logging.getLogger("concierge_agent")
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    parsed_cache: list[dict[str, Any]] = []
    try:
        yield stream, parsed_cache
    finally:
        root_logger.removeHandler(handler)
        parsed_cache.extend(
            json.loads(line) for line in stream.getvalue().splitlines() if line.strip()
        )


@pytest.fixture()
def fresh_tracing() -> Iterator[None]:
    """Reset the OpenTelemetry in-memory span recorder before and after a test."""
    configure_tracing(
        service_name="smart-concierge-agent-test",
        enable_console_export=False,
        enable_in_memory_export=True,
        force_reconfigure=True,
    )
    tracing_manager.clear_recorded_spans()
    yield
    tracing_manager.clear_recorded_spans()

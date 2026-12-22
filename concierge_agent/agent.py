"""ADK standard discovery module exporting `root_agent` and `app`."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from concierge_agent.agents.coordinator import build_concierge_coordinator
from concierge_agent.callbacks.plugin import ConciergeGovernancePlugin
from concierge_agent.config import ModelRouter, get_settings
from concierge_agent.memory.async_tasks import AsyncMemoryManager
from concierge_agent.memory.compaction import SlidingWindowHistoryCompactor
from concierge_agent.memory.store import get_memory_store
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig

_settings = get_settings()
_router = ModelRouter(_settings)
_store = get_memory_store(_settings.memory_db_path)
_compactor = SlidingWindowHistoryCompactor(
    max_turns=_settings.compaction_max_turns,
    max_token_budget=_settings.compaction_token_budget,
    recent_turns_to_keep=_settings.compaction_recent_turns,
)
_async_memory = AsyncMemoryManager(store=_store, compactor=_compactor)
_governance_plugin = ConciergeGovernancePlugin(
    memory_store=_store,
    compactor=_compactor,
    async_memory=_async_memory,
)

root_agent = build_concierge_coordinator(_router)
app = App(
    name="smart_concierge_agent",
    root_agent=root_agent,
    plugins=[_governance_plugin],
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=max(2, _settings.compaction_max_turns // 2),
        overlap_size=1,
        token_threshold=_settings.compaction_token_budget,
        event_retention_size=_settings.compaction_recent_turns,
    ),
    context_cache_config=ContextCacheConfig(),
    resumability_config=ResumabilityConfig(is_resumable=True),
)

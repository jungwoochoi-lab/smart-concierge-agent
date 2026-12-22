"""Root Coordinator agent, ADK App assembly (with compaction & resumability), and SQLite Runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.runners import Runner

from concierge_agent.agents.sub_agents import (
    build_booking_concierge_agent,
    build_trip_planning_pipeline,
)
from concierge_agent.callbacks.hitl import ApprovalPromptCallback, HumanInTheLoopGate
from concierge_agent.callbacks.plugin import ConciergeGovernancePlugin
from concierge_agent.config import (
    ConciergeSettings,
    ModelRouter,
    SecretManagerResolver,
    TaskComplexity,
    get_settings,
)
from concierge_agent.memory.async_tasks import AsyncMemoryManager
from concierge_agent.memory.compaction import SlidingWindowHistoryCompactor
from concierge_agent.memory.store import (
    SQLiteConciergeMemoryStore,
    create_adk_session_service,
    set_memory_store,
)
from concierge_agent.observability.logger import configure_logging, get_logger
from concierge_agent.observability.tracing import configure_tracing
from concierge_agent.prompts import COORDINATOR_INSTRUCTION
from concierge_agent.tools.booking_tools import save_traveler_preference

logger = get_logger("agents.coordinator")


@dataclass
class ConciergeRuntime:
    """Bundled runtime holding the ADK App, Runner, governance plugin, memory store, and async worker."""

    settings: ConciergeSettings
    model_router: ModelRouter
    root_agent: LlmAgent
    app: App
    runner: Runner
    governance_plugin: ConciergeGovernancePlugin
    memory_store: SQLiteConciergeMemoryStore
    compactor: SlidingWindowHistoryCompactor
    async_memory: AsyncMemoryManager
    session_service: Any


def build_concierge_coordinator(router: ModelRouter) -> LlmAgent:
    """Assemble the root coordinator agent with strategic Flash/Pro sub-agent delegation."""
    trip_planning_pipeline = build_trip_planning_pipeline(router)
    booking_agent = build_booking_concierge_agent(router)

    return LlmAgent(
        name="concierge_coordinator",
        model=router.select_model(TaskComplexity.FAST_TRIAGE),
        description=(
            "Root Smart Travel & Lifestyle Concierge coordinator performing fast intent triage "
            "(Gemini Flash) and delegating to multi-agent research/planning and booking teams."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        tools=[save_traveler_preference],
        sub_agents=[trip_planning_pipeline, booking_agent],
    )


def build_concierge_runtime(
    settings: ConciergeSettings | None = None,
    *,
    memory_store: SQLiteConciergeMemoryStore | None = None,
    session_service: Any | None = None,
    interactive_approval_callback: ApprovalPromptCallback | None = None,
) -> ConciergeRuntime:
    """Construct the complete ADK multi-agent application, persistent SQLite runner, and telemetry."""
    cfg = settings or get_settings()
    cfg.ensure_data_directories()
    configure_logging(cfg.log_level)
    configure_tracing(
        service_name=cfg.otel_service_name,
        enable_console_export=cfg.otel_console_export,
        enable_in_memory_export=True,
    )

    # Resolve credentials dynamically (Secret Manager first when enabled, else env fallback)
    secret_resolver = SecretManagerResolver(cfg)
    _, secret_source = secret_resolver.resolve_secret(cfg.secret_manager_api_key_name)

    store = memory_store or SQLiteConciergeMemoryStore(cfg.memory_db_path)
    set_memory_store(store)

    compactor = SlidingWindowHistoryCompactor(
        max_turns=cfg.compaction_max_turns,
        max_token_budget=cfg.compaction_token_budget,
        recent_turns_to_keep=cfg.compaction_recent_turns,
    )
    async_memory = AsyncMemoryManager(store=store, compactor=compactor)

    hitl_gate = HumanInTheLoopGate(
        enabled=cfg.require_hitl_for_bookings,
        interactive_approval_callback=interactive_approval_callback,
    )
    governance_plugin = ConciergeGovernancePlugin(
        memory_store=store,
        compactor=compactor,
        async_memory=async_memory,
        hitl_gate=hitl_gate,
    )

    router = ModelRouter(cfg)
    root_agent = build_concierge_coordinator(router)

    compaction_config = EventsCompactionConfig(
        compaction_interval=max(2, cfg.compaction_max_turns // 2),
        overlap_size=1,
        token_threshold=cfg.compaction_token_budget,
        event_retention_size=cfg.compaction_recent_turns,
    )
    app = App(
        name="smart_concierge_agent",
        root_agent=root_agent,
        plugins=[governance_plugin],
        events_compaction_config=compaction_config,
        context_cache_config=ContextCacheConfig(),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    resolved_session_service = session_service or create_adk_session_service(
        cfg.adk_session_db_url
    )
    runner = Runner(
        app=app,
        session_service=resolved_session_service,
        auto_create_session=True,
    )

    logger.info(
        event="concierge_runtime_initialized",
        message="Initialized Smart Travel & Lifestyle Concierge multi-agent ADK runtime.",
        data={
            "model_routing": router.describe_routing_table(),
            "secret_source": secret_source,
            "hitl_enabled": cfg.require_hitl_for_bookings,
            "compaction_max_turns": cfg.compaction_max_turns,
        },
    )

    return ConciergeRuntime(
        settings=cfg,
        model_router=router,
        root_agent=root_agent,
        app=app,
        runner=runner,
        governance_plugin=governance_plugin,
        memory_store=store,
        compactor=compactor,
        async_memory=async_memory,
        session_service=resolved_session_service,
    )

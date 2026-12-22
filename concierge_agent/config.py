"""Configuration, Secret Manager abstraction (with local fallback), and Model Routing."""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from concierge_agent.observability.logger import get_logger

_PLACEHOLDER_VALUES = {
    "",
    "your-gcp-project-id",
    "your-gemini-api-key-here",
    "replace-me",
    "changeme",
}

logger = get_logger("config")


class TaskComplexity(StrEnum):
    """Classifies agent workloads to route between fast Flash and deep-reasoning Pro models."""

    FAST_TRIAGE = "fast_triage"
    FAST_SEARCH = "fast_search"
    FAST_SUMMARY = "fast_summary"
    COMPLEX_PLANNING = "complex_planning"
    HIGH_STAKES_REASONING = "high_stakes_reasoning"


class ConciergeSettings(BaseSettings):
    """Runtime settings loaded strictly from environment variables or Secret Manager."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    google_genai_use_vertexai: bool = Field(default=False, alias="GOOGLE_GENAI_USE_VERTEXAI")
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="us-central1", alias="GOOGLE_CLOUD_LOCATION")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    use_secret_manager: bool = Field(default=False, alias="USE_SECRET_MANAGER")
    secret_manager_api_key_name: str = Field(
        default="concierge-gemini-api-key",
        alias="SECRET_MANAGER_API_KEY_NAME",
    )

    flash_model: str = Field(default="gemini-3.8-flash", alias="CONCIERGE_FLASH_MODEL")
    pro_model: str = Field(default="gemini-4-argon", alias="CONCIERGE_PRO_MODEL")

    memory_db_path: str = Field(default="data/concierge_memory.db", alias="CONCIERGE_DB_PATH")
    adk_session_db_url: str = Field(
        default="sqlite+aiosqlite:///data/adk_sessions.db",
        alias="CONCIERGE_ADK_SESSION_DB_URL",
    )

    compaction_max_turns: int = Field(default=8, ge=2, alias="CONCIERGE_COMPACTION_MAX_TURNS")
    compaction_token_budget: int = Field(
        default=2400, ge=200, alias="CONCIERGE_COMPACTION_TOKEN_BUDGET"
    )
    compaction_recent_turns: int = Field(
        default=4, ge=1, alias="CONCIERGE_COMPACTION_RECENT_TURNS"
    )

    log_level: str = Field(default="INFO", alias="CONCIERGE_LOG_LEVEL")
    otel_service_name: str = Field(
        default="smart-concierge-agent", alias="CONCIERGE_OTEL_SERVICE_NAME"
    )
    otel_console_export: bool = Field(default=False, alias="CONCIERGE_OTEL_CONSOLE_EXPORT")
    require_hitl_for_bookings: bool = Field(
        default=True, alias="CONCIERGE_REQUIRE_HITL_FOR_BOOKINGS"
    )

    def ensure_data_directories(self) -> None:
        """Create local directories required for SQLite persistence if needed."""
        mem_path = Path(self.memory_db_path)
        if mem_path.parent and str(mem_path.parent) not in {".", ""}:
            mem_path.parent.mkdir(parents=True, exist_ok=True)
        if "sqlite" in self.adk_session_db_url and "///" in self.adk_session_db_url:
            raw_path = self.adk_session_db_url.split("///", maxsplit=1)[1]
            if raw_path and raw_path != ":memory:":
                db_parent = Path(raw_path).parent
                if db_parent and str(db_parent) not in {".", ""}:
                    db_parent.mkdir(parents=True, exist_ok=True)


class SecretManagerResolver:
    """Resolves runtime secrets from Google Cloud Secret Manager with local env fallback."""

    def __init__(self, settings: ConciergeSettings) -> None:
        self._settings = settings

    def _is_usable_value(self, value: str | None) -> bool:
        return bool(value and value.strip().lower() not in _PLACEHOLDER_VALUES)

    def resolve_secret(
        self,
        secret_id: str,
        *,
        fallback_env_vars: tuple[str, ...] = ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        version: str = "latest",
    ) -> tuple[str | None, str]:
        """Fetch a secret from Google Secret Manager or fall back cleanly to local env vars.

        Returns:
            A tuple of ``(secret_value_or_none, source_name)`` where ``source_name`` is
            ``"secret_manager"``, ``"env:<VAR>"``, or ``"unconfigured"``.
        """
        if self._settings.use_secret_manager and self._is_usable_value(
            self._settings.google_cloud_project
        ):
            try:
                from google.cloud import secretmanager  # type: ignore[import-untyped]

                client = secretmanager.SecretManagerServiceClient()
                resource_name = (
                    f"projects/{self._settings.google_cloud_project}"
                    f"/secrets/{secret_id}/versions/{version}"
                )
                response = client.access_secret_version(request={"name": resource_name})
                payload = response.payload.data.decode("utf-8").strip()
                if self._is_usable_value(payload):
                    logger.info(
                        event="secret_resolved",
                        message="Loaded runtime credential from Google Secret Manager.",
                        data={"source": "secret_manager", "secret_id": secret_id},
                    )
                    return payload, "secret_manager"
            except Exception as exc:
                logger.warning(
                    event="secret_manager_fallback",
                    message=(
                        "Google Secret Manager unavailable in current environment; "
                        "falling back to local environment variables."
                    ),
                    data={"secret_id": secret_id, "reason": type(exc).__name__},
                )

        for env_name in fallback_env_vars:
            candidate = os.getenv(env_name)
            if not self._is_usable_value(candidate):
                if env_name == "GOOGLE_API_KEY":
                    candidate = self._settings.google_api_key
                elif env_name == "GEMINI_API_KEY":
                    candidate = self._settings.gemini_api_key
            if self._is_usable_value(candidate):
                logger.info(
                    event="secret_resolved",
                    message="Loaded runtime credential from local environment fallback.",
                    data={"source": f"env:{env_name}", "secret_id": secret_id},
                )
                return candidate.strip() if candidate else None, f"env:{env_name}"

        logger.warning(
            event="secret_unconfigured",
            message=(
                "No live Gemini API key found; offline mock/eval mode remains fully operational."
            ),
            data={"secret_id": secret_id},
        )
        return None, "unconfigured"


class ModelRouter:
    """Strategic model router separating fast Flash tasks from complex Pro reasoning."""

    _FLASH_COMPLEXITIES = {
        TaskComplexity.FAST_TRIAGE,
        TaskComplexity.FAST_SEARCH,
        TaskComplexity.FAST_SUMMARY,
    }
    _PRO_COMPLEXITIES = {
        TaskComplexity.COMPLEX_PLANNING,
        TaskComplexity.HIGH_STAKES_REASONING,
    }

    def __init__(self, settings: ConciergeSettings) -> None:
        self._settings = settings

    def select_model(self, complexity: TaskComplexity) -> str:
        """Select Gemini Flash for low-latency tasks and Gemini Pro for complex planning."""
        if complexity in self._PRO_COMPLEXITIES:
            return self._settings.pro_model
        return self._settings.flash_model

    def describe_routing_table(self) -> dict[str, str]:
        """Return an inspectable mapping of every task complexity to its configured model."""
        return {complexity.value: self.select_model(complexity) for complexity in TaskComplexity}


@lru_cache(maxsize=1)
def get_settings() -> ConciergeSettings:
    """Return cached ConciergeSettings instance."""
    return ConciergeSettings()

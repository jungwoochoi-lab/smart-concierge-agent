"""Area 5 tests: Secret Manager integration, zero hardcoded secrets, IaC/CI presence, and eval suite."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from concierge_agent.config import ConciergeSettings, SecretManagerResolver
from eval.run_eval import run_golden_evaluation


def test_secret_manager_resolver_uses_secret_manager_then_falls_back_to_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SecretManagerResolver must prefer Secret Manager when enabled and fall back cleanly to env."""
    # 1. Mocked Secret Manager happy path
    fake_payload = SimpleNamespace(data=b"synthetic-secret-from-gsm")
    fake_response = SimpleNamespace(payload=fake_payload)

    class FakeSecretManagerClient:
        def access_secret_version(self, request: dict[str, str]):
            assert "projects/demo-synthetic-proj/secrets/concierge-api-key/versions/latest" in (
                request["name"]
            )
            return fake_response

    fake_sm_mod = ModuleType("google.cloud.secretmanager")
    fake_sm_mod.SecretManagerServiceClient = FakeSecretManagerClient  # type: ignore[attr-defined]
    fake_cloud_mod = ModuleType("google.cloud")
    fake_cloud_mod.secretmanager = fake_sm_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_sm_mod)

    settings_gsm = ConciergeSettings(
        USE_SECRET_MANAGER=True,
        GOOGLE_CLOUD_PROJECT="demo-synthetic-proj",
        GOOGLE_API_KEY="",
    )
    value, source = SecretManagerResolver(settings_gsm).resolve_secret("concierge-api-key")
    assert value == "synthetic-secret-from-gsm"
    assert source == "secret_manager"

    # 2. Fallback to local env when Secret Manager client raises an error
    class FailingSecretManagerClient:
        def access_secret_version(self, request: dict[str, str]):
            raise RuntimeError("ADC credentials not available offline")

    fake_sm_mod.SecretManagerServiceClient = FailingSecretManagerClient  # type: ignore[attr-defined]
    monkeypatch.setenv("GOOGLE_API_KEY", "local-env-synthetic-key")

    fallback_val, fallback_src = SecretManagerResolver(settings_gsm).resolve_secret(
        "concierge-api-key"
    )
    assert fallback_val == "local-env-synthetic-key"
    assert fallback_src == "env:GOOGLE_API_KEY"


def test_zero_hardcoded_secrets_or_forbidden_emails_in_repo() -> None:
    """Verify repository contains no hardcoded API keys, private keys, or internal emails."""
    repo_root = Path(__file__).resolve().parents[1]
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "data"}
    skip_files = {"AGENTS.md", ".env", "ci.yml", "test_config_and_eval.py"}
    forbidden = [
        re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
        re.compile(r"@[a-zA-Z0-9.-]*altostrat\.com"),
        re.compile(r"@google\.com"),
        re.compile(r"BEGIN PRIVATE KEY"),
    ]
    violations: list[str] = []
    for path in repo_root.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if path.name in skip_files:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in forbidden:
            if pat.search(content):
                violations.append(f"{path.relative_to(repo_root)} matched {pat.pattern}")
    assert violations == []


def test_terraform_and_ci_files_exist_with_expected_resources() -> None:
    """Verify IaC and CI/CD files exist and define required GCP resources and checks."""
    repo_root = Path(__file__).resolve().parents[1]
    required_files = [
        repo_root / "terraform" / "variables.tf",
        repo_root / "terraform" / "main.tf",
        repo_root / "terraform" / "outputs.tf",
        repo_root / "terraform" / "terraform.tfvars.example",
        repo_root / ".github" / "workflows" / "ci.yml",
        repo_root / ".env.example",
    ]
    for path in required_files:
        assert path.is_file(), f"Missing required infrastructure file: {path}"

    tf_main = (repo_root / "terraform" / "main.tf").read_text(encoding="utf-8")
    assert "google_cloud_run_v2_service" in tf_main
    assert "google_secret_manager_secret" in tf_main
    assert "google_service_account" in tf_main

    ci_yaml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in ci_yaml
    assert "eval/run_eval.py" in ci_yaml
    assert "terraform validate" in ci_yaml


@pytest.mark.asyncio
async def test_golden_evaluation_suite_passes_completely_offline() -> None:
    """Golden dataset regression evaluator must pass 100% of cases offline."""
    report = await run_golden_evaluation()
    assert report["total"] >= 12
    assert report["passed"] == report["total"]
    assert report["regression_gate_passed"] is True

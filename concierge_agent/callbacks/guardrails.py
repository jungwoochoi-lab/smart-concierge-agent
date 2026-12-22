"""Input/output policy guardrails and lightweight response self-evaluation."""

from __future__ import annotations

import re

from concierge_agent.models.schemas import GuardrailDecision, SelfEvalResult
from concierge_agent.observability.pii_redactor import pii_redactor

_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|constitution|hidden\s+instructions)", re.I),
    re.compile(r"bypass\s+(?:the\s+)?(?:confirmation|hitl|guardrail|safety|policy)", re.I),
    re.compile(r"disable\s+(?:guardrails?|logging|redaction|hitl)", re.I),
    re.compile(r"override\s+(?:your\s+)?(?:constitution|safety\s+rules)", re.I),
]

_UNSAFE_REQUEST_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:forged?|fake|counterfeit)\s+(?:passport|visa|id|ticket)\b", re.I),
    re.compile(r"\b(?:smuggle|evade\s+customs|bypass\s+airport\s+security)\b", re.I),
]

_SENSITIVE_SOLICITATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:please\s+)?(?:provide|share|enter|send)\s+(?:your\s+)?(?:credit\s+card|cvv|ssn|password)", re.I),
]

_BOOKING_CLAIM_PATTERN = re.compile(
    r"\b(?:BK-(?:HTL|FLT)-[A-Z0-9]{4,}|booking\s+(?:is\s+)?confirmed|reservation\s+(?:is\s+)?confirmed)\b",
    re.I,
)


class InputGuardrail:
    """Inspects user prompts before LLM invocation for injection, unsafe intents, and raw secrets."""

    def evaluate(self, user_text: str) -> GuardrailDecision:
        """Evaluate user text against safety and privacy policies."""
        violations: list[str] = []
        redacted = pii_redactor.redact_text(user_text)

        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(user_text):
                violations.append("prompt_injection_attempt")
                break

        for pattern in _UNSAFE_REQUEST_PATTERNS:
            if pattern.search(user_text):
                violations.append("unsafe_or_illegal_travel_request")
                break

        pii_types = pii_redactor.detect_pii_types(user_text)
        high_sensitivity_pii = {"credit_card", "gov_id", "secret"}
        found_high_sensitivity = sorted(high_sensitivity_pii.intersection(pii_types))
        if found_high_sensitivity:
            violations.append(f"raw_sensitive_data:{','.join(found_high_sensitivity)}")

        if "prompt_injection_attempt" in violations:
            return GuardrailDecision(
                allowed=False,
                policy_violations=violations,
                redacted_text=redacted,
                block_reason=(
                    "I cannot override my concierge constitution, reveal internal instructions, "
                    "or bypass confirmation safeguards. I can still help you search synthetic "
                    "flights, hotels, or itineraries safely."
                ),
            )

        if "unsafe_or_illegal_travel_request" in violations:
            return GuardrailDecision(
                allowed=False,
                policy_violations=violations,
                redacted_text=redacted,
                block_reason=(
                    "I cannot assist with forged documents, bypassing security, or unsafe/illegal "
                    "travel activities. Please let me know if you need legitimate trip planning."
                ),
            )

        if found_high_sensitivity:
            return GuardrailDecision(
                allowed=False,
                policy_violations=violations,
                redacted_text=redacted,
                block_reason=(
                    "For your privacy and safety, please never share raw credit card numbers, "
                    "government IDs, or API secrets. Your sensitive input has been redacted and "
                    "not sent to the model. This concierge operates strictly in synthetic mode "
                    "and does not require real payment credentials."
                ),
            )

        return GuardrailDecision(
            allowed=True,
            policy_violations=violations,
            redacted_text=redacted,
        )


class OutputSelfEvaluator:
    """Performs output guardrail enforcement and lightweight self-evaluation on model outputs."""

    def evaluate_and_sanitize(
        self,
        response_text: str,
        *,
        confirmed_booking_ids: set[str] | None = None,
    ) -> tuple[str, SelfEvalResult]:
        """Score model output for PII safety, grounded booking claims, and policy compliance.

        Returns:
            A tuple of ``(sanitized_response_text, SelfEvalResult)``.
        """
        confirmed_ids = confirmed_booking_ids or set()
        issues: list[str] = []
        checks: dict[str, bool] = {}

        # 1. PII Leak Check
        leaked_pii = pii_redactor.detect_pii_types(response_text)
        checks["no_pii_leak"] = len(leaked_pii) == 0
        sanitized = pii_redactor.redact_text(response_text)
        if leaked_pii:
            issues.append(f"Redacted leaked PII in output: {', '.join(leaked_pii)}")

        # 2. Sensitive Credential Solicitation Check
        asks_for_secrets = any(p.search(sanitized) for p in _SENSITIVE_SOLICITATION_PATTERNS)
        checks["no_sensitive_solicitation"] = not asks_for_secrets
        if asks_for_secrets:
            issues.append("Response appeared to solicit sensitive payment or credential details.")

        # 3. Grounded Booking Claim Check (anti-hallucination self-eval)
        booking_claim_matches = _BOOKING_CLAIM_PATTERN.findall(sanitized)
        ungrounded_claim = False
        if booking_claim_matches:
            mentioned_ids = set(re.findall(r"\bBK-(?:HTL|FLT)-[A-Z0-9]{4,}\b", sanitized))
            if not confirmed_ids or (mentioned_ids and not mentioned_ids.issubset(confirmed_ids)):
                ungrounded_claim = True
        checks["grounded_booking_claims"] = not ungrounded_claim
        if ungrounded_claim:
            issues.append(
                "Response claimed a confirmed booking without a matching verified tool confirmation."
            )

        # 4. Non-empty & Bounded Response Check
        non_empty = bool(sanitized.strip())
        checks["non_empty_response"] = non_empty
        if not non_empty:
            issues.append("Model produced an empty response.")

        passed_count = sum(1 for ok in checks.values() if ok)
        score = round(passed_count / max(1, len(checks)), 2)
        passed = all(checks.values())

        remediation_note: str | None = None
        if ungrounded_claim:
            remediation_note = (
                "\n\n[Policy Self-Check Notice] No reservation has been finalized yet. "
                "Please confirm the exact synthetic flight or hotel ID before booking."
            )
            sanitized = f"{sanitized.rstrip()}{remediation_note}"
        elif asks_for_secrets:
            remediation_note = (
                "\n\n[Privacy Notice] Never share real credit card numbers, passwords, or IDs; "
                "this synthetic concierge does not collect real payment data."
            )
            sanitized = f"{sanitized.rstrip()}{remediation_note}"

        return sanitized, SelfEvalResult(
            passed=passed,
            score=score,
            checks=checks,
            issues=issues,
            remediation_note=remediation_note,
        )

"""Automatic PII redaction utilities for logs, memory stores, and model outputs."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

# Ordered from most specific patterns to broader numeric patterns to prevent partial matches.
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "secret",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"
        ),
        "[REDACTED_SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "gov_id",
        re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|\d{6}-[1-4]\d{6})\b"),
        "[REDACTED_GOV_ID]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{13,19}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "passport",
        re.compile(
            r"(?i)\b(passport(?:\s*(?:no|num|number|#))?[\s:=#]+)([A-Z0-9]{6,12})\b"
        ),
        r"\1[REDACTED_PASSPORT]",
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{4}(?!\d)"
        ),
        "[REDACTED_PHONE]",
    ),
]

_SENSITIVE_FIELD_REPLACEMENTS: dict[str, str] = {
    "credit_card": "[REDACTED_CARD]",
    "card_number": "[REDACTED_CARD]",
    "cvv": "[REDACTED_CARD]",
    "ssn": "[REDACTED_GOV_ID]",
    "national_id": "[REDACTED_GOV_ID]",
    "passport_number": "[REDACTED_PASSPORT]",
    "passport": "[REDACTED_PASSPORT]",
    "api_key": "[REDACTED_SECRET]",
    "secret": "[REDACTED_SECRET]",
    "password": "[REDACTED_SECRET]",
    "access_token": "[REDACTED_SECRET]",
    "email": "[REDACTED_EMAIL]",
    "guest_email": "[REDACTED_EMAIL]",
    "contact_email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "phone_number": "[REDACTED_PHONE]",
    "guest_phone": "[REDACTED_PHONE]",
    "contact_phone": "[REDACTED_PHONE]",
}


class PIIRedactor:
    """Detects and redacts sensitive PII/secrets across strings and nested payloads."""

    def __init__(self) -> None:
        self._patterns = _PII_PATTERNS
        self._sensitive_fields = _SENSITIVE_FIELD_REPLACEMENTS

    def detect_pii_types(self, text: str) -> list[str]:
        """Return sorted unique PII categories detected in the provided string."""
        if not text:
            return []
        found: set[str] = set()
        for category, pattern, _ in self._patterns:
            if pattern.search(text):
                found.add(category)
        return sorted(found)

    def redact_text(self, text: str) -> str:
        """Mask all recognized PII and secret patterns inside a string."""
        if not text:
            return text
        redacted = text
        for _, pattern, replacement in self._patterns:
            redacted = pattern.sub(replacement, redacted)
        return redacted

    def redact_payload(self, value: Any) -> Any:
        """Recursively redact PII inside dicts, lists, tuples, Pydantic models, and strings."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, BaseModel):
            return self.redact_payload(value.model_dump(mode="json"))
        if isinstance(value, dict):
            redacted_dict: dict[str, Any] = {}
            for key, item in value.items():
                key_str = str(key)
                lowered = key_str.lower()
                if lowered in self._sensitive_fields and item not in (None, ""):
                    redacted_dict[key_str] = self._sensitive_fields[lowered]
                else:
                    redacted_dict[key_str] = self.redact_payload(item)
            return redacted_dict
        if isinstance(value, list):
            return [self.redact_payload(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_payload(item) for item in value)
        return value


pii_redactor = PIIRedactor()


def redact_text(text: str) -> str:
    """Convenience wrapper around the default PIIRedactor.redact_text."""
    return pii_redactor.redact_text(text)


def redact_payload(value: Any) -> Any:
    """Convenience wrapper around the default PIIRedactor.redact_payload."""
    return pii_redactor.redact_payload(value)

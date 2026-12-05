from __future__ import annotations

import re
from typing import Any

_EMPLOYEE_RECORD_RE = re.compile(
    r"(?m)^\s*[A-Z]{2,12}EMP\d+\s*\|[^\r\n]*$",
    re.IGNORECASE,
)
_SENSITIVE_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


def sanitize_chunk_for_llm(
    chunk: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """Redact employee rows and common direct identifiers from model context."""
    sanitized = dict(chunk)
    text = str(sanitized.get("text", ""))
    text, employee_rows = _EMPLOYEE_RECORD_RE.subn(
        "[EMPLOYEE RECORD REDACTED]", text
    )
    redactions = employee_rows
    for pattern in _SENSITIVE_PATTERNS:
        text, count = pattern.subn("[REDACTED]", text)
        redactions += count
    sanitized["text"] = text
    return sanitized, redactions

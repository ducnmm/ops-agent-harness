from __future__ import annotations

import re
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"(sk-[a-zA-Z0-9_-]{12,})"),
    re.compile(r"(AIza[0-9A-Za-z_-]{20,})"),
    re.compile(r"(Bearer\s+[a-zA-Z0-9._-]{12,})", re.IGNORECASE),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?([^\s'\",;&]{6,})"),
]
_QUERY_SECRET_RE = re.compile(r"([?&](?:api_?key|key|token|access_token|secret)=)([^&\s'\"#]+)", re.IGNORECASE)


def redact_text(text: str) -> str:
    """Scrub secret-like tokens (API keys, Google AIza keys, Bearer tokens, URL query keys) from text."""
    masked = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    for pat in _SECRET_PATTERNS:
        masked = pat.sub("[REDACTED]", masked)
    return masked


def redact_payload(value: Any) -> Any:
    """Recursively scrub secret-like keys and values before persisting runs, messages, or traces."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if any(tok in k.lower() for tok in ("api_key", "secret", "password", "token", "authorization")):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_payload(v)
        return cleaned
    return value

"""I/O Adapters: normalize messy reality into typed events.

Handles: user text input, observation normalization, redaction,
rate limiting, and schema parsing.
"""

from __future__ import annotations

import re
from typing import Any

from mad.models import Event, EventType, SecurityContext, _new_id


class InputAdapter:
    """Converts raw user input into typed Event objects."""

    def __init__(self, operator: str = "user", session_id: str | None = None) -> None:
        self.operator = operator
        self.session_id = session_id or _new_id()

    def user_text(self, text: str, trace_id: str | None = None) -> Event:
        """Convert user text input to a typed Event.

        Raises ValueError if nothing is left after sanitizing.
        """
        clean = self._sanitize(text)
        if not clean:
            raise ValueError("text must be non-empty")
        return Event(
            type=EventType.USER_INPUT,
            payload={"text": clean},
            provenance=f"user:{self.operator}",
            security_context=SecurityContext(
                operator=self.operator,
                session_id=self.session_id,
            ),
            trace_id=trace_id or _new_id(),
        )

    def observation(self, data: dict[str, Any], source: str = "environment",
                    trace_id: str | None = None) -> Event:
        """Convert an external observation to a typed Event."""
        return Event(
            type=EventType.OBSERVATION,
            payload=self._redact_sensitive(data),
            provenance=f"observation:{source}",
            security_context=SecurityContext(
                operator=self.operator,
                session_id=self.session_id,
            ),
            trace_id=trace_id or _new_id(),
        )

    def system_event(self, message: str, trace_id: str | None = None) -> Event:
        """Create a system event."""
        return Event(
            type=EventType.SYSTEM,
            payload={"message": message},
            provenance="system",
            security_context=SecurityContext(
                operator="system",
                session_id=self.session_id,
            ),
            trace_id=trace_id or _new_id(),
        )

    @staticmethod
    def _sanitize(text: str) -> str:
        """Basic input sanitization (remove null bytes, normalize whitespace)."""
        text = text.replace("\x00", "")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    _SENSITIVE_KEYS = frozenset({"password", "secret", "token", "api_key", "private_key"})
    _MAX_REDACT_DEPTH = 10

    @staticmethod
    def _redact_sensitive(data: dict[str, Any], _depth: int = 0) -> dict[str, Any]:
        """Redact values whose key looks sensitive, at any level of nesting."""
        return {
            k: "[REDACTED]"
            if any(sk in str(k).lower() for sk in InputAdapter._SENSITIVE_KEYS)
            else InputAdapter._redact_value(v, _depth + 1)
            for k, v in data.items()
        }

    @staticmethod
    def _redact_value(value: Any, depth: int) -> Any:
        """Redact inside dicts and lists; replace anything nested too deeply."""
        if not isinstance(value, (dict, list, tuple)):
            return value
        if depth >= InputAdapter._MAX_REDACT_DEPTH:
            return "[TOO_DEEP]"
        if isinstance(value, dict):
            return InputAdapter._redact_sensitive(value, depth)
        return [InputAdapter._redact_value(v, depth + 1) for v in value]


class OutputAdapter:
    """Formats agent outputs for external consumption."""

    @staticmethod
    def format_text(text: str) -> dict[str, Any]:
        return {"type": "text", "content": text}

    @staticmethod
    def format_error(error: str, code: str = "UNKNOWN") -> dict[str, Any]:
        return {"type": "error", "code": code, "message": error}

    @staticmethod
    def format_escalation(plan_summary: str, reasons: list[str],
                          evidence_refs: list[str]) -> dict[str, Any]:
        return {
            "type": "escalation",
            "plan_summary": plan_summary,
            "reasons": reasons,
            "evidence_refs": evidence_refs,
            "message": "Human review required.",
        }

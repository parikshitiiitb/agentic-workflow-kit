"""
Typed error taxonomy for agent tool execution.

Structured errors let the LLM reason about failures and decide next steps:
  - RATE_LIMIT   → retry with exponential backoff
  - TIMEOUT      → retry immediately (transient infra hiccup)
  - AUTH_FAILURE → escalate, do not retry
  - INVALID_INPUT → fix the input, do not retry
  - PARTIAL_RESPONSE → resume from last good state

Each ToolError carries a `suggestion` field that is injected back into
the agent's context, guiding its next action without hallucination.

Author: Parikshit Sharma
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Type


class ErrorKind(Enum):
    RATE_LIMIT        = "rate_limit"        # Retry with backoff
    TIMEOUT           = "timeout"           # Retry immediately
    PARTIAL_RESPONSE  = "partial_response"  # Resume from last good state
    AUTH_FAILURE      = "auth_failure"      # Do not retry — escalate
    INVALID_INPUT     = "invalid_input"     # Do not retry — fix input
    NOT_FOUND         = "not_found"         # Resource does not exist
    CONFLICT          = "conflict"          # Resource already exists
    QUOTA_EXCEEDED    = "quota_exceeded"    # Hard limit hit — escalate
    UNKNOWN           = "unknown"           # Escalate to human


@dataclass
class ToolError:
    tool_name: str
    kind: ErrorKind
    message: str
    retryable: bool
    suggestion: str      # Shown to the LLM to guide its next action
    original_exc: Optional[Exception] = None

    def to_agent_message(self) -> str:
        """Format error for injection into LLM context."""
        return (
            f"[TOOL ERROR] Tool '{self.tool_name}' failed.\n"
            f"Error type: {self.kind.value}\n"
            f"Message: {self.message}\n"
            f"Retryable: {self.retryable}\n"
            f"Suggested action: {self.suggestion}"
        )


# ---------------------------------------------------------------------------
# Classification rules
# ---------------------------------------------------------------------------

_RATE_LIMIT_PATTERNS = [
    re.compile(r"rate.?limit", re.I),
    re.compile(r"too many requests", re.I),
    re.compile(r"429", re.I),
    re.compile(r"throttl", re.I),
]

_TIMEOUT_PATTERNS = [
    re.compile(r"timeout", re.I),
    re.compile(r"timed out", re.I),
    re.compile(r"deadline exceeded", re.I),
    re.compile(r"connection reset", re.I),
]

_AUTH_PATTERNS = [
    re.compile(r"401", re.I),
    re.compile(r"403", re.I),
    re.compile(r"unauthorized", re.I),
    re.compile(r"forbidden", re.I),
    re.compile(r"invalid.?api.?key", re.I),
    re.compile(r"authentication", re.I),
]

_NOT_FOUND_PATTERNS = [
    re.compile(r"404", re.I),
    re.compile(r"not found", re.I),
    re.compile(r"does not exist", re.I),
    re.compile(r"no such", re.I),
]

_CONFLICT_PATTERNS = [
    re.compile(r"409", re.I),
    re.compile(r"already exists", re.I),
    re.compile(r"conflict", re.I),
    re.compile(r"duplicate", re.I),
]

_QUOTA_PATTERNS = [
    re.compile(r"quota", re.I),
    re.compile(r"limit exceeded", re.I),
    re.compile(r"resource exhausted", re.I),
]

_INVALID_PATTERNS = [
    re.compile(r"400", re.I),
    re.compile(r"invalid.?(input|parameter|argument|value)", re.I),
    re.compile(r"validation error", re.I),
    re.compile(r"bad request", re.I),
]


def classify_error(exc: Exception, tool_name: str) -> ToolError:
    """Map raw exceptions to typed ToolError for LLM consumption.

    Inspects the exception type and message to infer the error category.
    Always returns a ToolError — never propagates the raw exception.
    """
    msg = str(exc)
    exc_type = type(exc).__name__

    # Check patterns in priority order
    if any(p.search(msg) or p.search(exc_type) for p in _RATE_LIMIT_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.RATE_LIMIT,
            message=msg,
            retryable=True,
            suggestion="Wait and retry with exponential backoff (2^attempt seconds).",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _TIMEOUT_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.TIMEOUT,
            message=msg,
            retryable=True,
            suggestion="Retry immediately — this is likely a transient network issue.",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _AUTH_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.AUTH_FAILURE,
            message=msg,
            retryable=False,
            suggestion="Do not retry. Escalate to a human to refresh credentials.",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _NOT_FOUND_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.NOT_FOUND,
            message=msg,
            retryable=False,
            suggestion="The resource does not exist. Verify the identifier and try a different approach.",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _CONFLICT_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.CONFLICT,
            message=msg,
            retryable=False,
            suggestion="Resource already exists. Check state and decide whether to reuse or rename.",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _QUOTA_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.QUOTA_EXCEEDED,
            message=msg,
            retryable=False,
            suggestion="Hard quota limit reached. Escalate to a human for quota increase.",
            original_exc=exc,
        )

    if any(p.search(msg) or p.search(exc_type) for p in _INVALID_PATTERNS):
        return ToolError(
            tool_name=tool_name,
            kind=ErrorKind.INVALID_INPUT,
            message=msg,
            retryable=False,
            suggestion="Input was rejected by the API. Review parameters and correct before retrying.",
            original_exc=exc,
        )

    # Fallback: unknown error — escalate
    return ToolError(
        tool_name=tool_name,
        kind=ErrorKind.UNKNOWN,
        message=msg,
        retryable=False,
        suggestion="Unknown error — escalate to a human for investigation.",
        original_exc=exc,
    )

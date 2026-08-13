"""Tests for typed error taxonomy."""
from __future__ import annotations

import pytest
from agent.errors import classify_error, ErrorKind, ToolError


def exc(msg: str) -> Exception:
    return Exception(msg)


class TestClassifyError:
    def test_rate_limit_by_message(self):
        err = classify_error(exc("429 Too Many Requests"), "my_tool")
        assert err.kind == ErrorKind.RATE_LIMIT
        assert err.retryable is True

    def test_timeout_by_message(self):
        err = classify_error(exc("Connection timed out after 30s"), "t")
        assert err.kind == ErrorKind.TIMEOUT
        assert err.retryable is True

    def test_auth_failure(self):
        err = classify_error(exc("401 Unauthorized - Invalid API Key"), "t")
        assert err.kind == ErrorKind.AUTH_FAILURE
        assert err.retryable is False

    def test_forbidden(self):
        err = classify_error(exc("403 Forbidden"), "t")
        assert err.kind == ErrorKind.AUTH_FAILURE
        assert err.retryable is False

    def test_not_found(self):
        err = classify_error(exc("404 Resource not found"), "t")
        assert err.kind == ErrorKind.NOT_FOUND
        assert err.retryable is False

    def test_conflict(self):
        err = classify_error(exc("409 Conflict: resource already exists"), "t")
        assert err.kind == ErrorKind.CONFLICT
        assert err.retryable is False

    def test_quota_exceeded(self):
        err = classify_error(exc("Quota limit exceeded for this project"), "t")
        assert err.kind == ErrorKind.QUOTA_EXCEEDED
        assert err.retryable is False

    def test_invalid_input(self):
        err = classify_error(exc("400 Bad Request: invalid parameter 'region'"), "t")
        assert err.kind == ErrorKind.INVALID_INPUT
        assert err.retryable is False

    def test_unknown_error(self):
        err = classify_error(exc("Something completely unexpected happened"), "t")
        assert err.kind == ErrorKind.UNKNOWN
        assert err.retryable is False

    def test_to_agent_message_contains_tool_name(self):
        err = classify_error(exc("timeout"), "deploy_tool")
        msg = err.to_agent_message()
        assert "deploy_tool" in msg
        assert "Retry" in msg or "retry" in msg

    def test_suggestion_never_empty(self):
        for msg in ["rate limit", "timed out", "401", "404", "409", "quota", "400", "unknown"]:
            err = classify_error(exc(msg), "t")
            assert err.suggestion, f"Expected non-empty suggestion for: {msg}"

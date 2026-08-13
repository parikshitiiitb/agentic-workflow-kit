"""Tests for WorkflowAgent orchestrator."""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from agent.core import WorkflowAgent
from agent.state import StateStore, WorkflowStep, StepStatus
from agent.tools import register_tool, unregister_tool
from agent.approvals import ApprovalGate, AutoApproveBackend, ApprovalDecision
from tests.test_state import make_mock_redis


@pytest.fixture(autouse=True)
def clean_tools():
    yield
    for name in ["noop_tool", "failing_tool", "approval_tool", "side_effect_tool"]:
        unregister_tool(name)


@pytest.fixture
def store():
    with patch("agent.state.redis") as mock_redis_module:
        mock_redis_module.from_url.return_value = make_mock_redis()
        return StateStore(redis_url="redis://localhost:6379")


@pytest.fixture
def auto_gate():
    return ApprovalGate(backend=AutoApproveBackend())


def make_agent(tools, store, gate):
    agent = WorkflowAgent(tools=tools, state_store=store, approval_gate=gate, max_retries=2)
    return agent


@pytest.mark.asyncio
async def test_step_completed_successfully(store, auto_gate):
    results = []

    @register_tool(name="noop_tool")
    def noop(x: int) -> dict:
        results.append(x)
        return {"done": True, "x": x}

    agent = make_agent([noop], store, auto_gate)
    step = WorkflowStep(step_id="s1", tool_name="noop_tool", inputs={"x": 42})
    result = await agent._execute_step("run-1", step)

    assert result["status"] == "completed"
    assert result["result"]["x"] == 42
    assert 42 in results


@pytest.mark.asyncio
async def test_idempotency_skips_completed_step(store, auto_gate):
    call_count = [0]

    @register_tool(name="side_effect_tool")
    def side_effect() -> dict:
        call_count[0] += 1
        return {"called": call_count[0]}

    agent = make_agent([side_effect], store, auto_gate)

    # Pre-mark step as completed in Redis
    run_id = store.create_run("test")
    step = WorkflowStep(step_id="s-idem", tool_name="side_effect_tool", inputs={})
    step.status = StepStatus.COMPLETED
    step.result = {"called": 1}
    store.upsert_step(run_id, step)

    result = await agent._execute_step(run_id, step)
    assert result["status"] == "skipped"
    assert call_count[0] == 0   # Never actually called


@pytest.mark.asyncio
async def test_retryable_error_retried(store, auto_gate):
    attempts = [0]

    @register_tool(name="failing_tool", max_retries=3)
    def flaky() -> dict:
        attempts[0] += 1
        if attempts[0] < 2:
            raise Exception("429 Too Many Requests")
        return {"ok": True}

    agent = make_agent([flaky], store, auto_gate)
    agent.max_retries = 3
    step = WorkflowStep(step_id="s-retry", tool_name="failing_tool", inputs={})
    result = await agent._execute_step(store.create_run("goal"), step)

    assert result["status"] == "completed"
    assert attempts[0] == 2


@pytest.mark.asyncio
async def test_non_retryable_error_terminal(store, auto_gate):
    @register_tool(name="failing_tool")
    def auth_fail() -> dict:
        raise Exception("401 Unauthorized")

    agent = make_agent([auth_fail], store, auto_gate)
    step = WorkflowStep(step_id="s-auth", tool_name="failing_tool", inputs={})
    result = await agent._execute_step(store.create_run("goal"), step)

    assert result["status"] == "terminal_failure"
    assert "401" in result["error"] or "auth" in result["error"].lower()


@pytest.mark.asyncio
async def test_approval_gate_rejection_stops_step(store):
    class AlwaysRejectBackend:
        async def request_approval(self, step):
            return ApprovalDecision.REJECTED

    gate = ApprovalGate(backend=AlwaysRejectBackend())

    @register_tool(name="approval_tool", requires_approval=True, is_reversible=False)
    def destructive_op() -> dict:
        return {"done": True}

    agent = make_agent([destructive_op], store, gate)
    step = WorkflowStep(step_id="s-appr", tool_name="approval_tool", inputs={})
    result = await agent._execute_step(store.create_run("goal"), step)

    assert result["status"] == "rejected"


@pytest.mark.asyncio
async def test_unknown_tool_returns_failed(store, auto_gate):
    agent = make_agent([], store, auto_gate)
    step = WorkflowStep(step_id="s-unk", tool_name="nonexistent_tool", inputs={})
    result = await agent._execute_step(store.create_run("goal"), step)
    assert result["status"] == "failed"
    assert "unknown" in result["error"].lower()

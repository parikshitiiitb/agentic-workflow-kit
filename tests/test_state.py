"""Tests for Redis-backed state machine."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
import time

from agent.state import (
    StateStore, WorkflowStep, StepStatus, WorkflowRun
)


def make_mock_redis():
    """Return an in-memory dict-backed mock Redis client."""
    store = {}
    sets = {}

    mock = MagicMock()

    def _set(key, val, ex=None):
        store[key] = val

    def _get(key):
        return store.get(key)

    def _sadd(key, *members):
        sets.setdefault(key, set()).update(members)

    def _smembers(key):
        return sets.get(key, set())

    def _expire(key, seconds):
        pass

    class FakePipeline:
        def set(self, *a, **kw): _set(*a, **kw); return self
        def sadd(self, *a, **kw): _sadd(*a, **kw); return self
        def expire(self, *a, **kw): _expire(*a, **kw); return self
        def execute(self): return []

    mock.set.side_effect = _set
    mock.get.side_effect = _get
    mock.sadd.side_effect = _sadd
    mock.smembers.side_effect = _smembers
    mock.expire.side_effect = _expire
    mock.pipeline.return_value = FakePipeline()
    return mock


@pytest.fixture
def store():
    with patch("agent.state.redis") as mock_redis_module:
        mock_client = make_mock_redis()
        mock_redis_module.from_url.return_value = mock_client
        s = StateStore(redis_url="redis://localhost:6379")
        return s


class TestStateStore:
    def test_create_run_returns_string_id(self, store):
        run_id = store.create_run("deploy staging")
        assert isinstance(run_id, str)
        assert len(run_id) == 36  # UUID4

    def test_get_run_returns_none_for_unknown(self, store):
        assert store.get_run("nonexistent-id") is None

    def test_create_and_get_run(self, store):
        run_id = store.create_run("test goal")
        run = store.get_run(run_id)
        assert run is not None
        assert run.goal == "test goal"
        assert run.run_id == run_id

    def test_upsert_and_get_step(self, store):
        run_id = store.create_run("goal")
        step = WorkflowStep(
            step_id="step-1",
            tool_name="create_bucket",
            inputs={"name": "my-bucket"},
        )
        store.upsert_step(run_id, step)
        fetched = store.get_step(run_id, "step-1")
        assert fetched is not None
        assert fetched.tool_name == "create_bucket"
        assert fetched.inputs == {"name": "my-bucket"}

    def test_is_completed_false_for_pending(self, store):
        run_id = store.create_run("goal")
        step = WorkflowStep(step_id="s1", tool_name="t", inputs={})
        store.upsert_step(run_id, step)
        assert store.is_completed(run_id, "s1") is False

    def test_is_completed_true_after_completion(self, store):
        run_id = store.create_run("goal")
        step = WorkflowStep(step_id="s1", tool_name="t", inputs={})
        step.status = StepStatus.COMPLETED
        store.upsert_step(run_id, step)
        assert store.is_completed(run_id, "s1") is True

    def test_is_completed_false_for_missing_step(self, store):
        run_id = store.create_run("goal")
        assert store.is_completed(run_id, "ghost-step") is False


class TestWorkflowStep:
    def test_valid_transition_pending_to_running(self):
        step = WorkflowStep(step_id="s", tool_name="t", inputs={})
        new_step = step.transition(StepStatus.RUNNING)
        assert new_step.status == StepStatus.RUNNING

    def test_invalid_transition_raises(self):
        step = WorkflowStep(step_id="s", tool_name="t", inputs={})
        step.status = StepStatus.COMPLETED
        with pytest.raises(ValueError, match="Invalid transition"):
            step.transition(StepStatus.RUNNING)

    def test_serialise_deserialise_roundtrip(self):
        step = WorkflowStep(
            step_id="abc",
            tool_name="deploy",
            inputs={"env": "prod"},
            status=StepStatus.RUNNING,
            result={"ok": True},
        )
        restored = WorkflowStep.from_dict(step.to_dict())
        assert restored.step_id   == step.step_id
        assert restored.tool_name == step.tool_name
        assert restored.status    == step.status
        assert restored.result    == step.result
        assert restored.inputs    == step.inputs

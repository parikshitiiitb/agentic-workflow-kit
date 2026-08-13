"""
Redis-backed state machine for agent workflows.

Every action writes state BEFORE execution — this is the idempotency guarantee.
On retry, the agent checks whether a step is already COMPLETED and skips it,
preventing duplicate side-effects (e.g., creating the same resource twice).

Author: Parikshit Sharma

State transitions:
    PENDING → RUNNING → AWAITING_APPROVAL → APPROVED → COMPLETED
                                           → REJECTED
              → FAILED → RETRYING → RUNNING
                       → TERMINAL_FAILURE
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional

import redis

logger = logging.getLogger(__name__)


class StepStatus(Enum):
    PENDING            = "pending"
    RUNNING            = "running"
    AWAITING_APPROVAL  = "awaiting_approval"
    APPROVED           = "approved"
    COMPLETED          = "completed"
    FAILED             = "failed"
    RETRYING           = "retrying"
    REJECTED           = "rejected"
    TERMINAL_FAILURE   = "terminal_failure"


# Valid state transitions (from → set of allowed tos)
_TRANSITIONS: Dict[StepStatus, set] = {
    StepStatus.PENDING:           {StepStatus.RUNNING},
    StepStatus.RUNNING:           {StepStatus.AWAITING_APPROVAL, StepStatus.COMPLETED, StepStatus.FAILED},
    StepStatus.AWAITING_APPROVAL: {StepStatus.APPROVED, StepStatus.REJECTED},
    StepStatus.APPROVED:          {StepStatus.COMPLETED, StepStatus.RUNNING},
    StepStatus.COMPLETED:         set(),
    StepStatus.FAILED:            {StepStatus.RETRYING, StepStatus.TERMINAL_FAILURE},
    StepStatus.RETRYING:          {StepStatus.RUNNING},
    StepStatus.REJECTED:          set(),
    StepStatus.TERMINAL_FAILURE:  set(),
}


@dataclass
class WorkflowStep:
    step_id: str
    tool_name: str
    inputs: Dict[str, Any]
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    attempt: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def transition(self, new_status: StepStatus) -> "WorkflowStep":
        """Return a new step with validated status transition."""
        allowed = _TRANSITIONS.get(self.status, set())
        if new_status not in allowed:
            raise ValueError(
                f"Invalid transition: {self.status.value} → {new_status.value}. "
                f"Allowed: {[s.value for s in allowed]}"
            )
        return WorkflowStep(
            step_id=self.step_id,
            tool_name=self.tool_name,
            inputs=self.inputs,
            status=new_status,
            result=self.result,
            error=self.error,
            attempt=self.attempt,
            created_at=self.created_at,
            updated_at=time.time(),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowStep":
        data = dict(data)
        data["status"] = StepStatus(data["status"])
        return cls(**data)


@dataclass
class WorkflowRun:
    run_id: str
    goal: str
    created_at: float
    status: str = "running"         # running | completed | failed
    step_ids: List[str] = field(default_factory=list)


class StateStore:
    """
    Persists workflow state in Redis.

    Key schema:
        workflow:run:{run_id}          → JSON WorkflowRun metadata
        workflow:step:{run_id}:{step_id} → JSON WorkflowStep
        workflow:index:{run_id}        → Redis Set of step_ids

    All keys use TTL_SECONDS TTL to prevent unbounded growth.
    """

    TTL_SECONDS = 86_400  # 24 hours

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self._r = redis.from_url(redis_url, decode_responses=True)

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------

    def create_run(self, goal: str) -> str:
        """Initialise a new workflow run. Returns run_id."""
        run_id = str(uuid.uuid4())
        run = WorkflowRun(run_id=run_id, goal=goal, created_at=time.time())
        key = self._run_key(run_id)
        self._r.set(key, json.dumps(asdict(run)), ex=self.TTL_SECONDS)
        logger.info("Created workflow run %s: %s", run_id, goal)
        return run_id

    def get_run(self, run_id: str) -> Optional[WorkflowRun]:
        raw = self._r.get(self._run_key(run_id))
        if raw is None:
            return None
        data = json.loads(raw)
        return WorkflowRun(**data)

    def complete_run(self, run_id: str, success: bool = True) -> None:
        run = self.get_run(run_id)
        if run:
            run.status = "completed" if success else "failed"
            self._r.set(self._run_key(run_id), json.dumps(asdict(run)), ex=self.TTL_SECONDS)

    # ------------------------------------------------------------------
    # Step CRUD
    # ------------------------------------------------------------------

    def get_step(self, run_id: str, step_id: str) -> Optional[WorkflowStep]:
        raw = self._r.get(self._step_key(run_id, step_id))
        if raw is None:
            return None
        return WorkflowStep.from_dict(json.loads(raw))

    def upsert_step(self, run_id: str, step: WorkflowStep) -> None:
        """Write step state BEFORE executing the action (idempotency guarantee)."""
        step.updated_at = time.time()
        pipe = self._r.pipeline()
        pipe.set(
            self._step_key(run_id, step.step_id),
            json.dumps(step.to_dict()),
            ex=self.TTL_SECONDS,
        )
        pipe.sadd(self._index_key(run_id), step.step_id)
        pipe.expire(self._index_key(run_id), self.TTL_SECONDS)
        pipe.execute()

    def list_steps(self, run_id: str) -> List[WorkflowStep]:
        """Return all steps for a run, ordered by creation time."""
        step_ids = self._r.smembers(self._index_key(run_id))
        steps = [self.get_step(run_id, sid) for sid in step_ids]
        steps = [s for s in steps if s is not None]
        return sorted(steps, key=lambda s: s.created_at)

    def is_completed(self, run_id: str, step_id: str) -> bool:
        """Check if step already succeeded — skip on retry (idempotency)."""
        step = self.get_step(run_id, step_id)
        return step is not None and step.status == StepStatus.COMPLETED

    # ------------------------------------------------------------------
    # Key helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _run_key(run_id: str) -> str:
        return f"workflow:run:{run_id}"

    @staticmethod
    def _step_key(run_id: str, step_id: str) -> str:
        return f"workflow:step:{run_id}:{step_id}"

    @staticmethod
    def _index_key(run_id: str) -> str:
        return f"workflow:index:{run_id}"

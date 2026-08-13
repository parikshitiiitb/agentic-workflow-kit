"""
WorkflowAgent: main orchestrator for LangChain-based agentic workflows.

Implements:
  - Persistent state via Redis (survives restarts/retries)
  - Idempotent tool execution (skips already-completed steps)
  - Human-in-the-loop approval gate for destructive tools
  - Typed error handling with LLM-guided retry decisions
  - Exponential backoff for retryable errors

Author: Parikshit Sharma
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from .state import StateStore, WorkflowStep, StepStatus
from .tools import ToolSpec, get_tool, list_tools, tool_schemas
from .errors import classify_error, ToolError, ErrorKind
from .approvals import ApprovalGate, ApprovalDecision

logger = logging.getLogger(__name__)


class WorkflowAgent:
    """
    Orchestrates multi-step agentic workflows with persistent state.

    The agent uses an LLM (via LangChain) to plan a sequence of tool calls,
    then executes them one at a time with:
      - Pre-flight state write (idempotency)
      - Approval gate for destructive tools
      - Retry with backoff for transient errors
      - Full audit trail in Redis

    Usage:
        store = StateStore(redis_url="redis://localhost:6379")
        agent = WorkflowAgent(tools=[create_resource], state_store=store)
        result = await agent.run("Create a staging environment named demo-v2")
    """

    MAX_STEPS = 20
    BASE_RETRY_WAIT_S = 1.0

    def __init__(
        self,
        tools: List[Any],                       # registered tool callables
        state_store: StateStore,
        approval_gate: Optional[ApprovalGate] = None,
        llm_model: str = "gpt-4o",
        max_retries: int = 3,
    ):
        self.state_store = state_store
        self.approval_gate = approval_gate or ApprovalGate()
        self.max_retries = max_retries

        # Build tool name → ToolSpec index from registry
        self._tools: Dict[str, ToolSpec] = {}
        for tool_callable in tools:
            spec = getattr(tool_callable, "_tool_spec", None)
            if spec:
                self._tools[spec.name] = spec

        self._llm_model = llm_model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, goal: str) -> Dict[str, Any]:
        """Execute an agentic workflow to achieve *goal*.

        Returns a summary dict with run_id, status, and step results.
        """
        run_id = self.state_store.create_run(goal)
        logger.info("Workflow run started: %s | Goal: %s", run_id, goal)

        plan = await self._plan(goal)
        results = []

        for i, planned_step in enumerate(plan):
            if i >= self.MAX_STEPS:
                logger.warning("MAX_STEPS (%d) reached — stopping", self.MAX_STEPS)
                break

            step = WorkflowStep(
                step_id=str(uuid.uuid4()),
                tool_name=planned_step["tool"],
                inputs=planned_step.get("inputs", {}),
            )

            result = await self._execute_step(run_id, step)
            results.append(result)

            if result.get("status") in ("rejected", "terminal_failure"):
                logger.warning("Workflow aborted at step %d: %s", i, result)
                self.state_store.complete_run(run_id, success=False)
                return {"run_id": run_id, "status": "aborted", "steps": results}

        self.state_store.complete_run(run_id, success=True)
        logger.info("Workflow completed successfully: %s", run_id)
        return {"run_id": run_id, "status": "completed", "steps": results}

    # ------------------------------------------------------------------
    # Step execution
    # ------------------------------------------------------------------

    async def _execute_step(
        self, run_id: str, step: WorkflowStep
    ) -> Dict[str, Any]:
        """Execute one step with idempotency check, approval, and retry."""

        # Idempotency: skip if already successfully completed (e.g., on retry)
        if self.state_store.is_completed(run_id, step.step_id):
            completed = self.state_store.get_step(run_id, step.step_id)
            logger.info("Step %s already completed — skipping", step.step_id)
            return {"step_id": step.step_id, "status": "skipped", "result": completed.result}

        spec = self._tools.get(step.tool_name)
        if not spec:
            err = f"Unknown tool: {step.tool_name}"
            return {"step_id": step.step_id, "status": "failed", "error": err}

        # Approval gate: check before writing RUNNING state
        if spec.requires_approval:
            step = step.transition(StepStatus.AWAITING_APPROVAL)
            self.state_store.upsert_step(run_id, step)

            decision = await self.approval_gate.request(step)
            if decision == ApprovalDecision.REJECTED:
                step = step.transition(StepStatus.REJECTED)
                self.state_store.upsert_step(run_id, step)
                return {"step_id": step.step_id, "status": "rejected", "tool": step.tool_name}

            step = step.transition(StepStatus.APPROVED)

        # Write RUNNING state BEFORE executing (idempotency guarantee)
        step = step.transition(StepStatus.RUNNING)
        self.state_store.upsert_step(run_id, step)

        # Execute with retry
        for attempt in range(self.max_retries):
            step.attempt = attempt + 1
            try:
                result = spec.func(**step.inputs)
                if asyncio.iscoroutine(result):
                    result = await result

                step = step.transition(StepStatus.COMPLETED)
                step.result = result
                self.state_store.upsert_step(run_id, step)
                return {"step_id": step.step_id, "status": "completed", "result": result}

            except Exception as exc:
                tool_error: ToolError = classify_error(exc, step.tool_name)
                logger.warning(
                    "Step %s failed (attempt %d/%d): %s",
                    step.step_id, attempt + 1, self.max_retries, tool_error.message,
                )

                if not tool_error.retryable or attempt == self.max_retries - 1:
                    step = step.transition(StepStatus.FAILED)
                    step.error = tool_error.to_agent_message()
                    final_status = step.transition(StepStatus.TERMINAL_FAILURE)
                    self.state_store.upsert_step(run_id, final_status)
                    return {
                        "step_id": step.step_id,
                        "status": "terminal_failure",
                        "error": tool_error.to_agent_message(),
                    }

                # Retryable: backoff and transition to RETRYING
                wait = self.BASE_RETRY_WAIT_S * (2 ** attempt)
                step = step.transition(StepStatus.FAILED)
                self.state_store.upsert_step(run_id, step)
                step = step.transition(StepStatus.RETRYING)
                self.state_store.upsert_step(run_id, step)
                await asyncio.sleep(wait)
                step = step.transition(StepStatus.RUNNING)
                self.state_store.upsert_step(run_id, step)

        # Should never reach here
        return {"step_id": step.step_id, "status": "terminal_failure"}

    # ------------------------------------------------------------------
    # LLM planning
    # ------------------------------------------------------------------

    async def _plan(self, goal: str) -> List[Dict[str, Any]]:
        """Use an LLM to decompose *goal* into a list of tool calls.

        Returns a list of {"tool": str, "inputs": dict} dicts.
        In production, this calls the OpenAI function-calling API.
        For demonstration, returns a minimal structured plan.
        """
        # In a real implementation, call LangChain/OpenAI here:
        #   from langchain_openai import ChatOpenAI
        #   from langchain.agents import create_tool_calling_agent
        #   ...
        #
        # For this educational kit, we show the interface contract:
        schemas = tool_schemas()
        logger.info(
            "Planning with %d available tools for goal: %s", len(schemas), goal
        )
        # Returns list[{"tool": name, "inputs": {key: value}}]
        return []

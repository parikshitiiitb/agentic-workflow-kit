"""
Human-in-the-loop approval handler.

When a tool is marked `requires_approval=True`, the agent pauses and
routes the pending step to a human reviewer before execution.

Supports multiple approval backends:
  - CLI (interactive terminal prompt) — default for local development
  - Slack (posts a message with Approve/Reject buttons) — production
  - Auto-approve (for CI testing)

Author: Parikshit Sharma
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from enum import Enum
from typing import Optional, Protocol
import urllib.request

from .state import WorkflowStep

logger = logging.getLogger(__name__)


class ApprovalDecision(Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalBackend(Protocol):
    async def request_approval(self, step: WorkflowStep) -> ApprovalDecision:
        ...


class CLIApprovalBackend:
    """Interactive terminal prompt for local development."""

    async def request_approval(self, step: WorkflowStep) -> ApprovalDecision:
        print("\n" + "=" * 60)
        print("⚠️  HUMAN APPROVAL REQUIRED")
        print("=" * 60)
        print(f"Tool:    {step.tool_name}")
        print(f"Step ID: {step.step_id}")
        print(f"Inputs:  {json.dumps(step.inputs, indent=2)}")
        print("=" * 60)

        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None, lambda: input("Approve? [y/N]: ").strip().lower()
        )

        if answer in ("y", "yes"):
            print("✅ Approved")
            return ApprovalDecision.APPROVED
        print("❌ Rejected")
        return ApprovalDecision.REJECTED


class SlackApprovalBackend:
    """Posts an approval request to Slack and polls for the human response.

    Requires:
        SLACK_WEBHOOK_URL   — to post the request
        SLACK_APPROVAL_CHANNEL — channel where approval bot listens
        APPROVAL_POLL_INTERVAL_S — seconds between polls (default 5)
        APPROVAL_TIMEOUT_S       — seconds before auto-reject (default 300)
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        poll_interval_s: float = 5.0,
        timeout_s: float = 300.0,
    ):
        self.webhook_url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")
        self.poll_interval = poll_interval_s
        self.timeout = timeout_s

    async def request_approval(self, step: WorkflowStep) -> ApprovalDecision:
        if not self.webhook_url:
            logger.warning("SLACK_WEBHOOK_URL not set — falling back to CLI approval")
            return await CLIApprovalBackend().request_approval(step)

        payload = {
            "text": (
                f":warning: *Approval Required*\n"
                f"*Tool:* `{step.tool_name}`\n"
                f"*Step:* `{step.step_id}`\n"
                f"*Inputs:*\n```{json.dumps(step.inputs, indent=2)}```\n"
                f"Reply with `:white_check_mark:` to approve or `:x:` to reject."
            )
        }
        self._post_slack(payload)
        logger.info("Approval request posted to Slack for step %s", step.step_id)

        # In a full implementation, poll an approval store or use Slack socket mode.
        # Here we demonstrate the async polling contract:
        elapsed = 0.0
        while elapsed < self.timeout:
            await asyncio.sleep(self.poll_interval)
            elapsed += self.poll_interval
            decision = self._check_approval_store(step.step_id)
            if decision is not None:
                return decision

        logger.warning("Approval timed out for step %s — rejecting", step.step_id)
        return ApprovalDecision.REJECTED

    def _check_approval_store(self, step_id: str) -> Optional[ApprovalDecision]:
        """Poll an external store (e.g., Redis) for a human decision.

        Returns None if no decision yet.
        Implement by writing approved/rejected to a shared key from a Slack bot.
        """
        # Placeholder: wire up to your Slack bot's decision store
        return None

    def _post_slack(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception as exc:
            logger.error("Failed to post Slack approval request: %s", exc)


class AutoApproveBackend:
    """Always approves — use only in CI/testing."""

    async def request_approval(self, step: WorkflowStep) -> ApprovalDecision:
        logger.info("Auto-approving step %s (test mode)", step.step_id)
        return ApprovalDecision.APPROVED


class ApprovalGate:
    """Wraps approval backends with a unified interface.

    Backend selection:
        APPROVAL_BACKEND=cli    → CLIApprovalBackend (default)
        APPROVAL_BACKEND=slack  → SlackApprovalBackend
        APPROVAL_BACKEND=auto   → AutoApproveBackend (CI)
    """

    def __init__(self, backend: Optional[ApprovalBackend] = None):
        if backend is not None:
            self._backend = backend
        else:
            mode = os.getenv("APPROVAL_BACKEND", "cli").lower()
            if mode == "slack":
                self._backend = SlackApprovalBackend()
            elif mode == "auto":
                self._backend = AutoApproveBackend()
            else:
                self._backend = CLIApprovalBackend()

    async def request(self, step: WorkflowStep) -> ApprovalDecision:
        return await self._backend.request_approval(step)

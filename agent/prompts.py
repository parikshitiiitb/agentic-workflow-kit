"""
System prompts and few-shot examples for the WorkflowAgent.

Structured prompting principles applied here:
  1. Role definition — tells the LLM exactly what it is and is not
  2. Tool schema injection — complete tool specs at planning time
  3. State injection — current run state prevents re-planning completed steps
  4. Few-shot examples — show correct tool-call + error-handling patterns
  5. Negative examples — show what NOT to do (hallucinate tool names, skip approval)

Author: Parikshit Sharma
"""
from __future__ import annotations

from string import Template
from typing import List

# ---------------------------------------------------------------------------
# Planning prompt
# ---------------------------------------------------------------------------

PLANNING_SYSTEM_PROMPT = Template("""You are a precise AI orchestration agent. Your job is to decompose a user goal into a sequence of tool calls that achieve it safely and reliably.

## Available tools
$tool_schemas

## Rules you MUST follow
1. Only call tools listed above. Never invent tool names.
2. If a tool has `requires_approval: true`, include it in the plan — the approval gate will pause execution for a human to confirm.
3. If a tool has `is_reversible: false`, always add a verification step immediately after it.
4. Return ONLY a JSON array of steps. No explanation text outside the JSON.
5. If the goal cannot be achieved with the available tools, return: `{"error": "Cannot achieve goal with available tools", "reason": "..."}`

## Output format
Return a JSON array where each element is:
{
  "step": <int>,
  "tool": "<tool_name>",
  "inputs": {<key>: <value>},
  "rationale": "<one sentence why this step is needed>"
}

## Current workflow state
$current_state

## Goal
$goal
""")

# ---------------------------------------------------------------------------
# Error recovery prompt
# ---------------------------------------------------------------------------

ERROR_RECOVERY_PROMPT = Template("""A tool call failed during an agent workflow. Decide the best recovery action.

## Failed step
Tool: $tool_name
Error type: $error_kind
Error message: $error_message
Retryable: $retryable
Suggestion: $suggestion
Attempt: $attempt of $max_retries

## Remaining steps in plan
$remaining_steps

## Recovery options
A) RETRY — only if retryable=true and attempt < max_retries
B) SKIP — only if this step is not critical to the goal
C) ABORT — if the error is non-retryable and the goal cannot proceed
D) REPLAN — if the error reveals the original plan is infeasible

Return JSON: {"action": "RETRY|SKIP|ABORT|REPLAN", "reason": "<one sentence>"}
""")

# ---------------------------------------------------------------------------
# Few-shot examples (injected into planning prompt for complex goals)
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    {
        "goal": "Create an S3 bucket named 'ml-artifacts-prod' in us-east-1",
        "plan": [
            {
                "step": 1,
                "tool": "check_bucket_exists",
                "inputs": {"bucket_name": "ml-artifacts-prod"},
                "rationale": "Verify the bucket does not already exist before creating it (idempotency).",
            },
            {
                "step": 2,
                "tool": "create_s3_bucket",
                "inputs": {"bucket_name": "ml-artifacts-prod", "region": "us-east-1"},
                "rationale": "Create the bucket. Requires approval because is_reversible=false.",
            },
            {
                "step": 3,
                "tool": "verify_bucket_exists",
                "inputs": {"bucket_name": "ml-artifacts-prod"},
                "rationale": "Confirm creation succeeded before returning.",
            },
        ],
    },
    {
        "goal": "Deploy model version v3.2 to staging",
        "plan": [
            {
                "step": 1,
                "tool": "get_model_artifact",
                "inputs": {"model_name": "churn-model", "version": "v3.2"},
                "rationale": "Fetch the model artifact path from the registry.",
            },
            {
                "step": 2,
                "tool": "run_validation_gate",
                "inputs": {"model_path": "$step_1.artifact_path", "environment": "staging"},
                "rationale": "Run ML validation gate before deployment.",
            },
            {
                "step": 3,
                "tool": "deploy_model",
                "inputs": {"model_path": "$step_1.artifact_path", "environment": "staging", "replicas": 2},
                "rationale": "Deploy to staging. Requires approval — destructive operation.",
            },
        ],
    },
]


def build_planning_prompt(
    goal: str,
    tool_schemas: List[dict],
    current_state: dict | None = None,
) -> str:
    """Build the complete planning system prompt with tool schemas injected."""
    import json
    state_str = json.dumps(current_state or {}, indent=2)
    schemas_str = json.dumps(tool_schemas, indent=2)
    return PLANNING_SYSTEM_PROMPT.substitute(
        tool_schemas=schemas_str,
        current_state=state_str,
        goal=goal,
    )


def build_error_recovery_prompt(
    tool_name: str,
    error_kind: str,
    error_message: str,
    retryable: bool,
    suggestion: str,
    attempt: int,
    max_retries: int,
    remaining_steps: list,
) -> str:
    """Build the error recovery prompt for the LLM to decide next action."""
    import json
    return ERROR_RECOVERY_PROMPT.substitute(
        tool_name=tool_name,
        error_kind=error_kind,
        error_message=error_message,
        retryable=str(retryable),
        suggestion=suggestion,
        attempt=attempt,
        max_retries=max_retries,
        remaining_steps=json.dumps(remaining_steps, indent=2),
    )

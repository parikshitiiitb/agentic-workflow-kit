# agentic-workflow-kit

> Production patterns for LangChain AI agents.
> Persistent state · Idempotent tools · Human approval gates

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)]()

## Why naive agents fail in production

| Problem | Symptom | This kit's solution |
|---------|---------|---------------------|
| No persistent state | Retries re-execute completed steps | Redis-backed state machine |
| No idempotency | Duplicate side-effects on retry | Pre-flight state write |
| Tool failures unhandled | Agent halts or loops | Typed error responses |
| No human oversight | Irreversible mistakes | Approval gates before destructive actions |

## Quick start

```python
from agent import WorkflowAgent, StateStore
from agent.tools import register_tool

@register_tool(name="create_resource", requires_approval=True, is_reversible=False)
def create_resource(name: str, config: dict) -> dict:
    ...  # your implementation

store = StateStore(redis_url="redis://localhost:6379")
agent = WorkflowAgent(tools=[create_resource], state_store=store)
result = await agent.run("Create a staging environment named demo-v2")
```

## State machine

```
PENDING → RUNNING → AWAITING_APPROVAL → APPROVED → COMPLETED
                                      → REJECTED
          FAILED  → RETRYING → RUNNING
                  → TERMINAL_FAILURE
```

---
Parikshit Sharma — [LinkedIn](https://linkedin.com/in/parikshitlitb)

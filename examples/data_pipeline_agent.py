"""
Example: Data pipeline orchestration agent.

Demonstrates:
  - Chained tool calls with data passed between steps
  - Retry on rate-limited API calls
  - Non-reversible data write needing approval
  - Typed error handling for partial response

Run:
    APPROVAL_BACKEND=auto python examples/data_pipeline_agent.py

Author: Parikshit Sharma
"""
from __future__ import annotations

import asyncio
import logging
import random

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from agent.tools import register_tool
from agent.errors import classify_error


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

_call_count = {"extract": 0}   # simulate rate-limit on first call


@register_tool(
    name="extract_from_source",
    description="Extract raw data records from the upstream data source.",
    requires_approval=False,
    is_reversible=True,
    max_retries=3,
    tags=["data", "extract"],
)
def extract_from_source(source_id: str, start_date: str, end_date: str) -> dict:
    """Simulates a flaky API that rate-limits on the first call."""
    _call_count["extract"] += 1
    if _call_count["extract"] == 1:
        raise Exception("429 Too Many Requests — rate limit exceeded")
    print(f"  [extract] Extracted records from {source_id} ({start_date} → {end_date})")
    return {"source_id": source_id, "record_count": 12_450, "status": "ok"}


@register_tool(
    name="validate_schema",
    description="Validate extracted records against the expected feature schema.",
    requires_approval=False,
    is_reversible=True,
    tags=["data", "validate"],
)
def validate_schema(record_count: int, schema_version: str = "v2") -> dict:
    print(f"  [validate_schema] Validating {record_count:,} records against schema {schema_version}...")
    return {"valid": True, "schema_version": schema_version, "violations": 0}


@register_tool(
    name="write_to_feature_store",
    description="Write validated records to the production feature store.",
    requires_approval=True,     # Writing to prod requires approval
    is_reversible=False,
    max_retries=2,
    tags=["data", "write", "destructive"],
)
def write_to_feature_store(record_count: int, table: str) -> dict:
    print(f"  [write_to_feature_store] Writing {record_count:,} records to {table}...")
    return {"table": table, "records_written": record_count, "status": "success"}


@register_tool(
    name="trigger_model_retrain",
    description="Trigger an async model retrain job after feature data is updated.",
    requires_approval=True,
    is_reversible=False,
    tags=["model", "train"],
)
def trigger_model_retrain(table: str, model_name: str) -> dict:
    print(f"  [trigger_model_retrain] Queued retrain for {model_name} using {table}...")
    return {"job_id": "retrain-20240115-001", "model": model_name, "status": "queued"}


# ---------------------------------------------------------------------------
# Error handling demo
# ---------------------------------------------------------------------------

def demo_error_classification():
    """Show how raw exceptions map to typed ToolErrors."""
    print("\n--- Error Classification Demo ---")
    exceptions = [
        Exception("429 Too Many Requests"),
        Exception("Connection timed out after 30 seconds"),
        Exception("401 Unauthorized - Invalid API Key"),
        Exception("404 Resource not found: table 'features_v3'"),
        Exception("400 Bad Request: invalid parameter 'start_date'"),
        Exception("Something completely unexpected"),
    ]
    for exc in exceptions:
        err = classify_error(exc, "demo_tool")
        print(f"  [{err.kind.value:20}] retryable={err.retryable} | {str(exc)[:50]}")


if __name__ == "__main__":
    demo_error_classification()
    print("\n--- Data Pipeline Agent Demo (requires Redis for full run) ---")
    print("Register your StateStore and run:")
    print("  asyncio.run(agent.run('Extract and load features from source_id=s3://raw-data for 2024-01-01 to 2024-01-07'))")

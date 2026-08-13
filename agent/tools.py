"""
Tool registry with approval gate decorator.

Tools are first-class citizens: each carries metadata about reversibility,
approval requirements, and retry policy. The LLM sees this metadata when
deciding which tool to call and whether to request human approval.

Author: Parikshit Sharma
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolSpec:
    name: str
    func: Callable
    description: str
    requires_approval: bool = False
    is_reversible: bool = True
    max_retries: int = 3
    tags: List[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []

    def to_schema(self) -> dict:
        """Return a JSON-schema-style dict describing this tool for the LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "requires_approval": self.requires_approval,
            "is_reversible": self.is_reversible,
            "max_retries": self.max_retries,
            "tags": self.tags,
        }


# Module-level registry — populated via @register_tool decorator
_REGISTRY: Dict[str, ToolSpec] = {}


def register_tool(
    name: str,
    description: str = "",
    requires_approval: bool = False,
    is_reversible: bool = True,
    max_retries: int = 3,
    tags: Optional[List[str]] = None,
) -> Callable:
    """Decorator: register a callable as an agent-usable tool.

    Usage:
        @register_tool(name="create_bucket", requires_approval=True, is_reversible=False)
        def create_bucket(bucket_name: str, region: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        spec = ToolSpec(
            name=name,
            func=func,
            description=description or (func.__doc__ or "").strip().splitlines()[0],
            requires_approval=requires_approval,
            is_reversible=is_reversible,
            max_retries=max_retries,
            tags=tags or [],
        )
        _REGISTRY[name] = spec
        logger.debug("Registered tool: %s (approval=%s)", name, requires_approval)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        wrapper._tool_spec = spec   # attach spec for introspection
        return wrapper

    return decorator


def get_tool(name: str) -> ToolSpec:
    """Retrieve a registered tool by name. Raises KeyError if not found."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown tool: '{name}'. Registered tools: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]


def list_tools(tag: Optional[str] = None) -> List[ToolSpec]:
    """List all registered tools, optionally filtered by tag."""
    tools = list(_REGISTRY.values())
    if tag:
        tools = [t for t in tools if tag in t.tags]
    return tools


def tool_schemas() -> List[dict]:
    """Return JSON-schema representations of all tools (for LLM system prompt)."""
    return [spec.to_schema() for spec in _REGISTRY.values()]


def unregister_tool(name: str) -> None:
    """Remove a tool from the registry (useful in tests)."""
    _REGISTRY.pop(name, None)

"""Tests for tool registry."""
from __future__ import annotations

import pytest
from agent.tools import (
    register_tool, get_tool, list_tools, tool_schemas,
    unregister_tool, ToolSpec, _REGISTRY,
)


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure test tools are removed after each test."""
    yield
    for name in ["test_tool_a", "test_tool_b", "test_approval_tool"]:
        unregister_tool(name)


class TestRegisterTool:
    def test_decorator_registers_tool(self):
        @register_tool(name="test_tool_a", description="A test tool")
        def my_tool(x: int) -> int:
            return x * 2

        spec = get_tool("test_tool_a")
        assert spec.name == "test_tool_a"
        assert spec.description == "A test tool"

    def test_tool_callable_still_works(self):
        @register_tool(name="test_tool_b")
        def add(a: int, b: int) -> int:
            return a + b

        assert add(3, 4) == 7

    def test_approval_flag_stored(self):
        @register_tool(name="test_approval_tool", requires_approval=True, is_reversible=False)
        def dangerous_op() -> dict:
            return {}

        spec = get_tool("test_approval_tool")
        assert spec.requires_approval is True
        assert spec.is_reversible is False

    def test_get_tool_unknown_raises_key_error(self):
        with pytest.raises(KeyError, match="Unknown tool"):
            get_tool("nonexistent_tool_xyz")

    def test_list_tools_returns_all(self):
        @register_tool(name="test_tool_a", tags=["infra"])
        def t(): pass

        @register_tool(name="test_tool_b", tags=["data"])
        def t2(): pass

        tools = list_tools()
        names = [t.name for t in tools]
        assert "test_tool_a" in names
        assert "test_tool_b" in names

    def test_list_tools_filter_by_tag(self):
        @register_tool(name="test_tool_a", tags=["infra"])
        def t(): pass

        @register_tool(name="test_tool_b", tags=["data"])
        def t2(): pass

        infra_tools = list_tools(tag="infra")
        assert all("infra" in t.tags for t in infra_tools)
        assert not any(t.name == "test_tool_b" for t in infra_tools)

    def test_tool_schema_has_required_keys(self):
        @register_tool(name="test_tool_a")
        def t(): pass

        schemas = tool_schemas()
        a = next(s for s in schemas if s["name"] == "test_tool_a")
        assert "name" in a
        assert "description" in a
        assert "requires_approval" in a
        assert "is_reversible" in a

    def test_unregister_removes_tool(self):
        @register_tool(name="test_tool_a")
        def t(): pass
        unregister_tool("test_tool_a")
        with pytest.raises(KeyError):
            get_tool("test_tool_a")

    def test_docstring_used_as_description_if_none(self):
        @register_tool(name="test_tool_a")
        def documented_tool():
            """This is the tool docstring."""
            pass
        spec = get_tool("test_tool_a")
        assert "docstring" in spec.description.lower()

"""Built-in tools and registry assembly."""

from __future__ import annotations

from pathlib import Path

from .base import ToolContext, ToolOutcome, ToolRegistry, ToolResult, ToolSpec
from .calculator import CALCULATOR
from .docs import DOCS_TOOL
from .memory import MEMORY_TOOL
from .search import SEARCH_TOOL
from .todo import TodoStore, make_todo_tool
from .weather import WEATHER_TOOL

__all__ = [
    "ToolContext",
    "ToolOutcome",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "TodoStore",
    "build_registry",
]


def build_registry(data_dir: Path, knowledge_dir: Path) -> tuple[ToolRegistry, TodoStore]:
    """Register the six built-in tools and return the shared todo store."""

    registry = ToolRegistry()
    registry.register(CALCULATOR)
    registry.register(SEARCH_TOOL)
    registry.register(DOCS_TOOL)
    registry.register(WEATHER_TOOL)
    todo_store = TodoStore(data_dir)
    registry.register(make_todo_tool(todo_store))
    registry.register(MEMORY_TOOL)
    return registry, todo_store

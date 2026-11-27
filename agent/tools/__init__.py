"""内置工具与注册表组装。

新增工具时通常需要改这里：
1. 从新模块导入 ToolSpec；
2. 在 build_registry 中 registry.register(...)；
3. 如果工具有状态（如 todo），先把依赖对象创建好，再通过工厂函数注入。
"""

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
    """注册六个内置工具，并返回共享的 TodoStore。

    返回 TodoStore 是因为 Runtime 还要用它生成工作记忆，API 还要用它
    给前端返回待办；不能只把 store 藏在 todo 工具闭包里。
    """

    registry = ToolRegistry()

    # 无状态工具：handler 只依赖每次传入的 ToolContext。
    registry.register(CALCULATOR)
    registry.register(SEARCH_TOOL)
    registry.register(DOCS_TOOL)
    registry.register(WEATHER_TOOL)

    # 有状态工具：TodoStore 负责持久化；工厂函数把 store 注入 handler。
    todo_store = TodoStore(data_dir)
    registry.register(make_todo_tool(todo_store))

    # 只读历史工具：需要 context.session，不直接访问文件。
    registry.register(MEMORY_TOOL)
    return registry, todo_store

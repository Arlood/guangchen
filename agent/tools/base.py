"""Tool contracts and execution registry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..errors import ToolExecutionError, ToolNotFound, ToolValidationError
from .validation import validate_arguments


@dataclass(slots=True)
class ToolContext:
    """Per-execution context.  Session-scoped tools must key data by session_id."""

    session_id: str
    data_dir: Path
    knowledge_dir: Path
    session: Any = None


@dataclass(slots=True)
class ToolResult:
    content: Any
    display: str | None = None


@dataclass(slots=True)
class ToolOutcome:
    ok: bool
    content: Any
    error_code: str | None = None
    error: str | None = None
    duration_ms: float = 0.0

    def model_payload(self, tool_name: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"tool": tool_name, "ok": self.ok}
        if self.ok:
            payload["result"] = self.content
        else:
            payload["error"] = {
                "code": self.error_code or "tool_error",
                "message": self.error or "工具执行失败",
            }
        return payload


ToolHandler = Callable[[ToolContext, dict[str, Any]], ToolResult]


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler = field(repr=False)

    def public_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Name -> tool registry with schema validation and safe error conversion."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        if not spec.name or not isinstance(spec.parameters, dict):
            raise ValueError("Tool requires a name and a JSON schema object")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFound(f"未知工具：{name}") from exc

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.public_schema() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolOutcome:
        started = time.perf_counter()
        try:
            spec = self.get(name)
            if not isinstance(arguments, dict):
                raise ToolValidationError("工具参数必须是一个 JSON 对象")
            validate_arguments(spec.parameters, arguments)
            result = spec.handler(context, arguments)
            if not isinstance(result, ToolResult):
                result = ToolResult(content=result)
            # Fail early if a tool accidentally returns a non-JSON object;
            # otherwise persistence or the LLM payload would break later.
            json.dumps(result.content, ensure_ascii=False)
            return ToolOutcome(
                ok=True,
                content=result.content,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ToolValidationError as exc:
            return ToolOutcome(
                ok=False,
                content={"error": exc.message},
                error_code=exc.code,
                error=exc.message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ToolNotFound as exc:
            return ToolOutcome(
                ok=False,
                content={"error": exc.message},
                error_code=exc.code,
                error=exc.message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ToolExecutionError as exc:
            return ToolOutcome(
                ok=False,
                content={"error": exc.message},
                error_code=exc.code,
                error=exc.message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:  # noqa: BLE001 - boundary must never crash the loop
            # Keep the concrete exception in server-side diagnostics only.
            message = f"工具内部错误：{type(exc).__name__}"
            return ToolOutcome(
                ok=False,
                content={"error": message},
                error_code="tool_execution_error",
                error=message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

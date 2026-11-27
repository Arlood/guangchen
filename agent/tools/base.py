"""工具契约与执行注册表。

教学导读
========
一个“工具”不是随便一个 Python 函数，而是包含四部分的契约：

    name        模型调用时使用的唯一名字
    description 告诉模型“什么时候该用它”
    parameters  参数 JSON Schema，告诉模型“参数长什么样”
    handler     真正的 Python 执行函数

为什么工具需要 Schema？
LLM 只会输出 JSON，它看不到 Python 类型注解。Schema 是人和模型之间的
机器可读合同；Runtime 在执行前用它做校验，可把“参数错了”变成模型能
理解的观察结果，而不是 Python TypeError。
"""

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
    """工具执行时能访问的“受限环境”。

    为什么不让工具直接拿到整个 Runtime？
    这是最小权限原则：工具只需要 session id、数据目录和知识库目录，不应
    接触 LLM 客户端、API Key 或 HTTP 请求对象。按 session 隔离数据的工具
    （如 todo）必须用 ``session_id`` 作为文件键。
    """

    session_id: str
    data_dir: Path
    knowledge_dir: Path
    # 只读历史工具（recall_memory）需要当前 Session；其他工具可忽略。
    session: Any = None


@dataclass(slots=True)
class ToolResult:
    """工具成功时返回的内容。

    ``content`` 必须是可 JSON 序列化的数据，因为它会进入 LLM context、
    session 文件和 API 响应。``display`` 只是给 UI/日志的短摘要，可选。
    """

    content: Any
    display: str | None = None


@dataclass(slots=True)
class ToolOutcome:
    """工具执行后的统一结果（成功或失败）。

    Runtime 不直接 try/except 每个工具，而是只看 ToolOutcome。这样工具
    内部无论发生参数错误、业务错误还是未知异常，都能被转换成结构化数据
    交给模型。
    """

    ok: bool
    content: Any
    error_code: str | None = None
    error: str | None = None
    duration_ms: float = 0.0

    def model_payload(self, tool_name: str) -> dict[str, Any]:
        """转换成回传给 LLM 的 TOOL_RESULT 结构（辅助方法）。"""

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
    """一个工具的完整定义；注册表里存的就是它。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler = field(repr=False)

    def public_schema(self) -> dict[str, Any]:
        """只暴露模型需要看的字段，不暴露 Python handler。"""

        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """按名称管理工具，并在执行前做 Schema 校验和异常隔离。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """注册工具；重复名称/空 Schema 在启动期直接报错。"""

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
        """返回给 system prompt 的工具定义列表。"""

        return [tool.public_schema() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolOutcome:
        """执行工具，但保证“任何失败都变成 ToolOutcome”。

        初学者可以把这里理解成 Agent 的“工具插座”：
        * 模型给出的名字/参数是不可信输入；
        * 执行前先查表、再校验 Schema；
        * handler 内部报错也不能穿透到主循环。

        注意 duration_ms 的计时包含查表、校验和执行的全部时间。
        """

        started = time.perf_counter()
        try:
            spec = self.get(name)

            # 模型可能输出 arguments=null 或数组；先做最基础的结构检查。
            if not isinstance(arguments, dict):
                raise ToolValidationError("工具参数必须是一个 JSON 对象")

            # 本地 JSON Schema 校验，错误会变成可回传模型的提示。
            validate_arguments(spec.parameters, arguments)

            # 执行真正的 Python 函数。
            result = spec.handler(context, arguments)
            if not isinstance(result, ToolResult):
                # 宽容处理：允许 handler 直接返回 content；但推荐显式
                # 构造 ToolResult，未来可带 display 元数据。
                result = ToolResult(content=result)

            # 提前验证 JSON 可序列化。否则错误会延迟到写 session 或
            # 发 HTTP 时才爆，定位成本更高。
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
            # 模型编了一个不存在的工具名。这不是程序 bug，而是模型需要
            # 被纠正的决策，所以作为普通工具失败返回。
            return ToolOutcome(
                ok=False,
                content={"error": exc.message},
                error_code=exc.code,
                error=exc.message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ToolExecutionError as exc:
            # 工具主动抛出的业务错误（如除以 0、找不到文档）。
            return ToolOutcome(
                ok=False,
                content={"error": exc.message},
                error_code=exc.code,
                error=exc.message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:  # noqa: BLE001 - boundary must never crash the loop
            # 未知异常只把类型告诉模型，详细对象留在服务端日志；
            # 避免异常字符串里夹带文件路径/内部实现细节。
            message = f"工具内部错误：{type(exc).__name__}"
            return ToolOutcome(
                ok=False,
                content={"error": message},
                error_code="tool_execution_error",
                error=message,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

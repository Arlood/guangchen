"""各层共享的类型化异常。

教学导读
========
为什么不用一个通用 Exception？
因为不同错误需要不同的 HTTP 状态和不同的处理策略：

* ``ConfigError``（503）：缺 Key/配置错误，不是用户输入问题；
* ``LLMError``（502）：上游模型失败，可重试；
* ``ProtocolError``（422）：模型输出格式错误，可让模型改正；
* ``SessionNotFound``（404）/``InvalidSession``（400）：会话问题；
* ``ToolError`` 及其子类：工具参数/执行问题，回传给模型而非崩溃。

每个异常带 ``code`` 和 ``http_status``，HTTP 层可以直接映射，不用写
一长串 isinstance 判断。
"""

from __future__ import annotations


class AgentError(Exception):
    """Base class for errors that are safe to surface to a user."""

    code = "agent_error"
    http_status = 400

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        payload = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ConfigError(AgentError):
    code = "config_error"
    http_status = 503


class LLMError(AgentError):
    code = "llm_error"
    http_status = 502

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        details: dict | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.retryable = retryable


class ProtocolError(AgentError):
    code = "protocol_error"
    http_status = 422


class SessionNotFound(AgentError):
    code = "session_not_found"
    http_status = 404


class InvalidSession(AgentError):
    code = "invalid_session"


class ToolError(AgentError):
    code = "tool_error"
    http_status = 400


class ToolNotFound(ToolError):
    code = "tool_not_found"


class ToolValidationError(ToolError):
    code = "tool_validation_error"


class ToolExecutionError(ToolError):
    code = "tool_execution_error"

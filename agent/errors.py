"""Typed errors used at the API and agent boundaries."""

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

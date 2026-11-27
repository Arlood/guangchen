"""MiniAgent: a small, framework-free agent runtime.

The package intentionally depends only on the Python standard library.  The
core loop lives in :mod:`agent.runtime`, the wire protocol in
:mod:`agent.protocol`, and the tool registry in :mod:`agent.tools`.
"""

from .runtime import AgentRuntime, RunResult
from .session import Session, SessionStore

__all__ = ["AgentRuntime", "RunResult", "Session", "SessionStore"]
__version__ = "0.1.0"

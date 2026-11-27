"""Environment-backed configuration.

Secrets are read from the environment (or a git-ignored ``.env`` file).  They
are never stored on the :class:`Config` object in a form that is serialised to
the browser, logs, or session files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Load a tiny, dependency-free subset of dotenv syntax.

    Existing environment variables always win.  We deliberately do not support
    command substitution or interpolation: a config file must stay data, not
    code.
    """

    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(slots=True)
class Config:
    # LLM connection.  There is intentionally no default API key.
    llm_provider: str = "openai"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    llm_timeout: float = 60.0
    llm_retries: int = 2
    llm_max_tokens: int = 1200

    # Runtime / context
    max_steps: int = 8
    max_input_chars: int = 8000
    context_token_budget: int = 6000
    context_recent_tokens: int = 2600
    summary_max_chars: int = 3600
    max_tool_result_chars: int = 3000
    max_parse_failures: int = 2

    # Storage and server
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    knowledge_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "knowledge")
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Config":
        """Build config from ``.env`` plus process environment."""

        path = env_file if env_file is not None else PROJECT_ROOT / ".env"
        _load_dotenv(path)

        project_root = Path(_env("AGENT_PROJECT_ROOT", str(PROJECT_ROOT))).resolve()
        data_dir = Path(_env("AGENT_DATA_DIR", str(project_root / "data"))).resolve()
        knowledge_dir = Path(
            _env("AGENT_KNOWLEDGE_DIR", str(project_root / "knowledge"))
        ).resolve()
        return cls(
            llm_provider=_env("AGENT_LLM_PROVIDER", "openai").lower() or "openai",
            base_url=_env("AGENT_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            api_key=_env("AGENT_LLM_API_KEY") or _env("OPENAI_API_KEY"),
            model=_env("AGENT_LLM_MODEL", "gpt-4o-mini"),
            temperature=_env_float("AGENT_TEMPERATURE", 0.2, 0.0, 2.0),
            llm_timeout=_env_float("AGENT_LLM_TIMEOUT", 60.0, 3.0, 300.0),
            llm_retries=_env_int("AGENT_LLM_RETRIES", 2, 0, 5),
            llm_max_tokens=_env_int("AGENT_LLM_MAX_TOKENS", 1200, 64, 32000),
            max_steps=_env_int("AGENT_MAX_STEPS", 8, 1, 20),
            max_input_chars=_env_int("AGENT_MAX_INPUT_CHARS", 8000, 100, 100000),
            context_token_budget=_env_int("AGENT_CONTEXT_TOKEN_BUDGET", 6000, 1200, 64000),
            context_recent_tokens=_env_int("AGENT_CONTEXT_RECENT_TOKENS", 2600, 400, 32000),
            summary_max_chars=_env_int("AGENT_SUMMARY_MAX_CHARS", 3600, 500, 20000),
            max_tool_result_chars=_env_int("AGENT_MAX_TOOL_RESULT_CHARS", 3000, 200, 20000),
            max_parse_failures=_env_int("AGENT_MAX_PARSE_FAILURES", 2, 1, 5),
            project_root=project_root,
            data_dir=data_dir,
            knowledge_dir=knowledge_dir,
            host=_env("AGENT_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("AGENT_PORT", 8000, 1, 65535),
        )

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.data_dir / "sessions",
            self.data_dir / "logs",
            self.data_dir / "todos",
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "mock":
            return True
        return bool(self.base_url and self.model and self.api_key)

    def public_dict(self) -> dict:
        """Safe-to-send configuration summary (never includes the key)."""

        return {
            "provider": self.llm_provider,
            "model": self.model,
            "base_url": self.base_url,
            "llm_configured": self.llm_configured,
            "max_steps": self.max_steps,
            "context_token_budget": self.context_token_budget,
            "context_recent_tokens": self.context_recent_tokens,
        }

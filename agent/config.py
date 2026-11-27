"""从环境变量（以及 git-ignored 的 ``.env``）读取配置。

教学导读
========
配置分两类：

* **可公开配置**：模型名、超时、上下文预算、端口；
* **秘密**：API Key。

本模块的原则是“环境变量优先，.env 只作为本地开发便利”。Key 只存在于
``Config.api_key`` 和 HTTP Authorization header 中，不会进入
``public_dict``，也不会被 session/trace 序列化。

为什么不把配置写死在代码里？
1. 密钥泄漏风险；
2. 同一份代码要部署到不同环境；
3. 测试可以注入临时目录/假模型。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """加载一个极小的 dotenv 子集，不引入第三方依赖。

    支持 ``KEY=VALUE``、``export KEY=VALUE``、单双引号；
    不支持命令替换/变量插值——配置文件只能是数据，不能变成代码。

    已存在的环境变量优先，方便生产环境覆盖 .env。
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
    """读取字符串环境变量并去掉首尾空白。"""

    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """读取整数配置，非法值回退默认值，并夹在 [minimum, maximum] 内。"""

    raw = _env(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    """读取浮点配置；不信任环境变量，始终做范围保护。"""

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
        """从 ``.env`` + 进程环境构造配置。

        读取顺序：先加载 .env（不覆盖已存在的环境变量），再逐项读取。
        所有数值都经范围夹取，避免 AGENT_MAX_STEPS=999999 之类的配置
        把服务拖死。
        """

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
        """确保运行时目录存在；幂等，可重复调用。"""

        for path in (
            self.data_dir,
            self.data_dir / "sessions",
            self.data_dir / "logs",
            self.data_dir / "todos",
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def llm_configured(self) -> bool:
        """是否具备调用模型的最小条件（Mock 模式视为已配置）。"""

        if self.llm_provider == "mock":
            return True
        return bool(self.base_url and self.model and self.api_key)

    def public_dict(self) -> dict:
        """可安全发送给浏览器的配置摘要：绝不包含 API Key。"""

        return {
            "provider": self.llm_provider,
            "model": self.model,
            "base_url": self.base_url,
            "llm_configured": self.llm_configured,
            "max_steps": self.max_steps,
            "context_token_budget": self.context_token_budget,
            "context_recent_tokens": self.context_recent_tokens,
        }

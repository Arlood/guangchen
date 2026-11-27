# 光尘 MiniAgent

> 代码仓库：<https://github.com/Arlood/guangchen>

一个**从零实现**的最小可用 Agent Runtime：不依赖 LangGraph、OpenHands、OpenClaw 等 Agent 框架，核心循环、协议解析、工具注册、会话隔离、上下文压缩、HTTP API 和 Web UI 均为自研。运行时仅使用 Python 标准库。

支持直接回答、工具调用、多轮追问、独立 session、跨会话持久化、最大轮次、基础异常处理、工具 trace 和自动化测试。

> **教学版代码**：核心 Python 文件均加入了详细中文注释，解释“为什么这样写”而不只是“这行做什么”。建议从 [docs/CODE_TOUR.md](docs/CODE_TOUR.md) 开始阅读。

<p align="center">
  <img src="agent/web/favicon.svg" width="72" height="72" alt="MiniAgent">
</p>

---

## 1. 快速开始

### 环境

- Python 3.10+
- 无第三方运行时依赖
- 一个兼容 OpenAI Chat Completions 的模型服务（也可以用离线 Mock 模式先看界面）

### 安装与配置

```bash
# 1. 进入项目
cd guangchen-miniagent

# 2. 创建配置（Windows PowerShell: copy .env.example .env）
cp .env.example .env

# 3. 编辑 .env，填入你自己的 Key。Key 只从这里读取，绝不写入代码。
# AGENT_LLM_BASE_URL=https://api.openai.com/v1
# AGENT_LLM_API_KEY=sk-...
# AGENT_LLM_MODEL=gpt-4o-mini
```

> 仓库里没有任何真实 LLM API Key。`.env` 被 `.gitignore` 忽略；不要将 Key 提交到 Git。

### 启动 Web UI

```bash
python -m agent server
# 浏览器打开 http://127.0.0.1:8000
```

也可以自定义端口：

```bash
python -m agent server --port 8080
```

### 启动 CLI

```bash
python -m agent chat
```

CLI 支持：

```text
/sessions            列出会话
/new [标题]          新建会话并切换
/switch <id>         切换会话
/current             显示当前会话
/todos               查看当前会话待办
/trace on|off        显示/隐藏本轮工具 trace
/export [路径]       导出当前会话为 Markdown
```

### 没有 API Key？离线 Mock 模式

仅用于验证 UI、工具循环和测试，**不是真实 LLM**：

```powershell
# PowerShell
$env:AGENT_LLM_PROVIDER="mock"
python -m agent server
```

```bash
# macOS / Linux
AGENT_LLM_PROVIDER=mock python -m agent server
```

Mock 模式可以演示：计算器、天气、待办、搜索和“天气 + 待办”的连续工具调用。

### 配置项

所有配置都可以写在 `.env` 或直接设为环境变量；**已存在的环境变量优先于 `.env`**。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `AGENT_LLM_PROVIDER` | `openai` | `openai`（任意兼容服务）或 `mock` |
| `AGENT_LLM_BASE_URL` | `https://api.openai.com/v1` | 需包含 API 版本前缀，或直接给完整 `/chat/completions` URL |
| `AGENT_LLM_API_KEY` | 空 | 必填（Mock 模式除外）；不会写入代码或日志 |
| `AGENT_LLM_MODEL` | `gpt-4o-mini` | 服务端支持的模型名 |
| `AGENT_MAX_STEPS` | `8` | 单轮用户消息最多几次模型决策 |
| `AGENT_TEMPERATURE` | `0.2` | 采样温度 |
| `AGENT_LLM_TIMEOUT` | `60` | 单次 HTTP 超时（秒） |
| `AGENT_LLM_RETRIES` | `2` | 瞬时错误重试次数 |
| `AGENT_LLM_MAX_TOKENS` | `1200` | 单次模型输出上限（若服务支持） |
| `AGENT_CONTEXT_TOKEN_BUDGET` | `6000` | 整个 prompt 的 token 预算（含系统提示与工具 Schema） |
| `AGENT_CONTEXT_RECENT_TOKENS` | `2600` | 压缩时优先保留的最近逐字内容 token 目标 |
| `AGENT_SUMMARY_MAX_CHARS` | `3600` | 滚动摘要最大字符数 |
| `AGENT_MAX_TOOL_RESULT_CHARS` | `3000` | 单条工具结果进入 context 前的裁剪上限 |
| `AGENT_MAX_PARSE_FAILURES` | `2` | 连续协议解析失败的最大次数 |
| `AGENT_MAX_INPUT_CHARS` | `8000` | 单条用户消息长度上限 |
| `AGENT_DATA_DIR` | `./data` | session、待办、日志目录 |
| `AGENT_KNOWLEDGE_DIR` | `./knowledge` | `search`/`read_docs` 的知识库目录 |
| `AGENT_HOST` / `AGENT_PORT` | `127.0.0.1` / `8000` | Web 服务监听地址 |

### 可选：安装为命令

```bash
python -m pip install -e .
miniagent server
```

### 运行测试

```bash
python -m unittest discover -s tests -v
```

测试完全离线，不需要 API Key，也不会请求真实模型服务。

---

## 2. 目录结构

```text
.
├── agent/
│   ├── runtime.py          # Agent 主循环（Step 1-4）
│   ├── protocol.py         # LLM 单 JSON 协议解析
│   ├── context.py          # context 组装、token 估算、滚动压缩
│   ├── session.py          # 会话模型、原子落盘、按会话加锁
│   ├── llm.py              # OpenAI-compatible HTTP 客户端 + 离线 Mock
│   ├── app.py              # 应用装配
│   ├── server.py           # 标准库 HTTP API + 静态资源
│   ├── cli.py              # 交互式 CLI
│   ├── trace.py            # 内存 trace + JSONL 执行日志
│   ├── tools/              # 工具注册表与六个工具
│   ├── prompts/system.md   # Agent 系统提示词
│   └── web/                # 无构建步骤的前端
├── knowledge/              # mock 搜索 / read_docs 的本地知识库
├── data/                   # 运行时数据（session、todo、日志，git 忽略）
├── docs/CODE_TOUR.md       # 教学版代码导读（推荐从这里开始）
├── tests/                  # unittest 测试套件
├── AI_PROMPTS_AND_PROBLEMS.md
├── .env.example
└── pyproject.toml
```

---

## 3. 系统设计

### 3.1 总体结构

```mermaid
flowchart LR
    U[用户输入] --> A[Web UI / CLI / HTTP API]
    A --> R[AgentRuntime]
    R --> C[ContextBuilder<br/>摘要 + 最近消息 + 工作记忆]
    R --> P[ProtocolParser]
    R --> L[ChatModel<br/>OpenAI-compatible / Mock]
    R --> T[ToolRegistry]
    T --> T1[calculator]
    T --> T2[search]
    T --> T3[read_docs]
    T --> T4[todo]
    T --> T5[weather]
    T --> T6[recall_memory]
    R --> S[SessionStore]
    S --> D[(data/sessions/*.json)]
    T4 --> D2[(data/todos/*.json)]
    R --> X[TraceRecorder]
    X --> D3[(data/logs/agent.jsonl)]
```

入口是 `AgentApplication`：它装配 `SessionStore`、`ToolRegistry`、`TodoStore`、`ChatModel` 和 `AgentRuntime`。Web 服务与 CLI 共用同一套 Runtime，不会出现两套行为。

### 3.2 主循环（对应题目 Step 1-4）

代码位置：[`agent/runtime.py`](agent/runtime.py)

1. **接收用户输入**：校验非空、长度上限，按 session 加锁，写入 user 消息并立即持久化。
2. **组装 context**：`ContextBuilder` 生成“系统指令 + 工具 Schema + 滚动摘要 + 工作记忆 + 最近逐字消息”。
3. **LLM 决策**：模型只能输出一个 JSON 对象；解析器提取 `thought`，以及 `final` 或 `tool_call`。
4. **分支与工具执行**：
   - `final`：写入 assistant 消息，结束本轮；
   - `tool_call`：由 `ToolRegistry` 做 Schema 校验、执行，把结果作为 `TOOL_RESULT` 加入消息，继续循环。
5. **继续或终止**：直到最终回答、达到 `AGENT_MAX_STEPS`、连续协议失败、或不可恢复错误。

Runtime 不依赖任何 Agent 框架，循环本身是一个显式的 `while steps < limit`。

### 3.3 LLM 输出协议与解析

系统提示词要求模型只输出以下两种 JSON 之一：

```json
{"thought":"一句简短的决策说明","final":"给用户的最终回答"}
```

```json
{"thought":"需要计算","tool_call":{"name":"calculator","arguments":{"expression":"(128+72)/4"}}}
```

`agent/protocol.py` 的解析逻辑：

- 支持纯 JSON、Markdown 代码围栏、JSON 前后夹带普通文字；
- 使用 `json.JSONDecoder.raw_decode` 扫描平衡对象，正确处理字符串中的大括号；
- 容忍 `answer` / `reasoning` / `action` 等等价字段名；
- 严格要求同一轮只能有 `final` 或 `tool_call` 之一；
- 工具参数必须是对象；字符串形式的参数会再解析一次；
- 解析失败返回结构化 `ProtocolError`，Runtime 会把错误反馈给模型并最多重试 `AGENT_MAX_PARSE_FAILURES` 次。

这满足“LLM 基于 Schema 自主决策调用 + 自行解析思考、工具调用与最终答案”的要求，而不是把关键解析藏在供应商 SDK 中。

### 3.4 工具注册机制

`ToolSpec` 包含：

- `name`
- `description`
- `parameters`：JSON Schema
- `handler`

`ToolRegistry.schemas()` 在每次 LLM 调用时生成工具定义，放入 system prompt，让模型自行决定。执行前会校验参数 Schema；工具内部抛出异常会被转换成结构化的 `ToolOutcome`，而不是让 Runtime 崩溃。

| 工具 | 作用 | 主要参数 |
|---|---|---|
| `calculator` | 手写 tokenizer + 递归下降解析器，不使用 `eval` | `expression` |
| `search` | 本地知识库 mock 检索，返回标题、摘要、path | `query`, `top_k` |
| `read_docs` | 白名单目录读取文档，防路径穿越 | `path`, `max_chars` |
| `todo` | 按 session 隔离的持久化待办，支持 add/list/complete/delete/clear | `action`, `text`, `id`, `status` |
| `weather` | 确定性离线模拟天气，明确标记 `is_mock` | `city`, `date` |
| `recall_memory` | 在当前会话完整历史中做关键词召回 | `query`, `limit` |

新增工具只需实现 `ToolSpec` 并注册，无需修改主循环。

### 3.5 Session 管理

每个 session 对应：

- `data/sessions/<session_id>.json`：完整消息、标题、轮次、摘要、压缩进度；
- `data/todos/<session_id>.json`：该会话独立待办。

因此：

```text
用户 A 窗口 1：session A1 → 查天气 + 记待办
用户 A 窗口 2：session A2 → 写周报 + 记待办
```

两个窗口的历史、上下文摘要和待办完全独立，可以随时切换回去继续聊。Web UI 通过 URL `?session=<id>` 绑定窗口；“新窗口”按钮会用当前 session 打开一个独立浏览器窗口。同一 session 的消息由进程内互斥锁串行处理，不同 session 可以并行。

存储采用“写临时文件 + `os.replace` 原子替换”，避免进程中断留下半个 JSON。会话 ID 经过严格正则校验，防止路径穿越。

### 3.6 Context 与 Memory

详细版见 [`knowledge/context-memory.md`](knowledge/context-memory.md)。实现位置：[`agent/context.py`](agent/context.py)。

每次发给 LLM 的消息顺序：

1. 系统提示词（角色、协议、安全边界、工具 Schema）；
2. 较早对话的滚动摘要（若有）；
3. 工作记忆：当前会话待办快照（若有）；
4. 最近的逐字消息：用户输入、助手思考/工具决策、工具结果、助手回答；
5. 若模型上轮格式错误，附加格式纠正消息。

**放入 context 的内容选择：**

| 信息 | 是否进入 context | 说明 |
|---|---|---|
| 用户输入 | 是，逐字 | 最近轮次完整保留 |
| Agent `thought` | 是 | 最近轮次保留全文，摘要中截短；UI 折叠展示 |
| 工具调用参数 | 是 | 结构化 JSON |
| 工具结果 | 是，但有上限 | 单条结果超过 `AGENT_MAX_TOOL_RESULT_CHARS` 会裁剪，裁剪后仍是合法 JSON |
| 完整历史 | 不全部进入 | 全量落盘；通过摘要和 `recall_memory` 召回 |
| 待办状态 | 是 | 每次模型调用前从 TodoStore 读取快照，自动注入 |
| API Key / HTTP Header | 否 | 从不进入 prompt、session、trace 或前端 |

**压缩触发与方式：**

- 每次模型调用前估算 token（CJK 约 1 token，其他约 4 字符/token）；
- 当系统提示 + 最近消息超过 `AGENT_CONTEXT_TOKEN_BUDGET` 时触发；
- 优先保留最近约 `AGENT_CONTEXT_RECENT_TOKENS` 的逐字内容；
- 从最老的**完整用户轮次**开始折叠进滚动摘要，绝不拆开“工具调用—工具结果”；
- 仍超预算则继续压缩较早轮次，但永远保留当前轮；
- 摘要超过 `AGENT_SUMMARY_MAX_CHARS` 时折叠更早部分，并提示可召回原文；
- 完整原文不删除，因此仍可通过 `recall_memory` 找回。

**Memory 召回时机与放置方式：**

- **自动召回（每次）**：待办快照作为工作记忆放在 system block；最近消息逐字放在末尾；
- **工具召回（按需）**：用户追问很久以前的内容，而摘要没有细节时，模型调用 `recall_memory`，结果作为普通 `TOOL_RESULT` 放回当前轮；
- **不跨会话**：召回工具只读当前 `ToolContext.session`；不同 session 不共享文件、待办或历史；
- **无复杂 RAG**：没有 embedding/向量数据库；这是题目允许的“基础压缩”。

### 3.7 异常处理与 trace

- **模型网络错误 / 4xx / 5xx**：`OpenAICompatibleClient` 对 408/429/5xx 做有限退避重试，然后转换为用户可读错误；失败轮次会写入会话并保留完整历史。
- **格式错误**：把解析错误反馈给模型，最多重试 `AGENT_MAX_PARSE_FAILURES` 次，超过则优雅结束。
- **未知工具 / 参数校验失败**：作为 `TOOL_RESULT` 错误返回模型，让模型自行纠正。
- **工具内部异常**：`ToolRegistry` 边界捕获，转换为 `ToolOutcome(ok=false)`，runtime 不崩溃。
- **达到最大轮次**：返回明确提示，不无限循环。
- **会话 / 存储错误**：API 返回结构化错误；原子写入避免损坏。
- **Trace**：当前轮事件随 API 响应返回，同时写入 `data/logs/agent.jsonl`。记录 `run_start`、`context_built`、`llm_request`、`llm_response`、`decision`、`tool_call`、`tool_result`、`final`、错误等事件；不记录完整 prompt、Authorization 或 Key。

### 3.8 HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 配置摘要、工具列表（不含 Key） |
| `GET` | `/api/tools` | 工具 Schema |
| `GET` | `/api/sessions` | 会话列表 |
| `POST` | `/api/sessions` | 新建会话，body 可含 `title` |
| `GET` | `/api/sessions/<id>` | 会话全文 + 待办 |
| `PATCH` | `/api/sessions/<id>` | 重命名，body `{"title":"..."}` |
| `DELETE` | `/api/sessions/<id>` | 删除会话 |
| `POST` | `/api/sessions/<id>/messages` | 发送消息，body `{"text":"..."}` |
| `GET` | `/api/sessions/<id>/todos` | 当前会话待办 |
| `GET` | `/api/sessions/<id>/export` | 导出 Markdown |

---

## 4. 测试用例

运行：

```bash
python -m unittest discover -s tests -v
```

当前共 **89 个测试用例**。测试使用 `tests/support.py` 中的 `ScriptedLLM` / `EchoLLM`，按脚本返回模型输出，因此可以精确验证循环、错误处理和工具参数，不依赖网络。

| 题目要求 | 对应测试 |
|---|---|
| LLM 输出解析：思考/工具/最终答案 | `test_protocol.py` |
| calculator 安全性、参数 Schema | `test_tools.py::CalculatorTests`、`test_tools.py::BuiltinToolTests` |
| 六个工具和注册机制 | `test_tools.py` |
| 独立 session / 持久化 / 并发锁 | `test_sessions.py`、`test_runtime.py::IsolationTests` |
| 纯对话追问 | `test_runtime.py::test_pure_conversation_follow_up_keeps_history` |
| 带工具的追问 + 待办状态 | `test_runtime.py::test_tool_follow_up_uses_persisted_todo_and_working_memory` |
| 最大轮次 | `test_runtime.py::test_max_steps_limits_tool_loop` |
| 工具调用 trace / 日志 | `test_runtime.py::ObservabilityAndSecurityTests` |
| 协议失败与重试 | `test_runtime.py::ProtocolFailureTests` |
| context 压缩 / 当前轮保护 / 工具对不拆分 | `test_context.py` |
| 压缩后召回原文 | `test_runtime.py::test_recall_memory_retrieves_fact_after_compression` |
| HTTP API / 静态资源 / 错误码 | `test_api.py` |
| LLM HTTP 客户端、重试、鉴权 | `test_llm.py` |
| Web 静态资源、DOM id、无内联脚本、工具标签 | `test_web_assets.py` |
| Key 不进入会话和日志 | `test_runtime.py::test_api_key_never_appears_in_session_or_logs` |

测试会在 `data/_test/` 下创建临时目录，运行结束后自动清理。

---

## 5. 安全与限制

**已做：**

- 无任何内置 API Key；只从环境变量 / git-ignored `.env` 读取；
- API Key 不出现在 session、trace、日志、health 响应、前端；
- 服务默认只监听 `127.0.0.1`；
- 知识库路径白名单，阻断 `../` 穿越；
- 计算器不使用 `eval`；
- 前端动态内容使用 `textContent` / DOM API，避免 XSS；启用 CSP；
- 工具参数 JSON Schema 校验；
- 原子写入与每会话锁；
- 最大轮次与最大输入长度。

**当前限制：**

- 这是本机单用户演示，不等同于生产级账号/鉴权系统；会话不是安全边界。
- 默认没有 HTTPS、登录、多租户隔离。
- 进程内锁只覆盖单个服务进程；多进程部署需要额外的跨进程锁/数据库。
- 搜索与天气是 mock；天气明确标注模拟数据。
- 压缩是确定性摘要，不做语义 embedding 或 LLM 摘要。
- 没有流式输出；UI 用状态提示模拟等待。
- 模型必须遵守 JSON 协议；不兼容原生 function-calling 消息。

---

## 6. 教学版代码导读

如果是第一次读 Agent 代码，建议先看 [`docs/CODE_TOUR.md`](docs/CODE_TOUR.md)：

- 先建立“Agent = 循环 + 工具”的心智模型；
- 按顺序阅读 Runtime → Protocol → Tools → Context → Session；
- 跟着一次请求的完整调用链，看数据如何流动；
- 手把手新增一个 `clock` 工具；
- 常见疑问、练习和术语表。

核心模块内也加入了大量中文注释，包括：

- 为什么工具结果要以 `TOOL_RESULT` 数据消息回传；
- 为什么压缩必须按完整用户轮次分组；
- 为什么当前轮永远不能压缩；
- 为什么 `os.replace` 能避免半个 JSON；
- 为什么前端禁用 `innerHTML`；
- 为什么 API Key 不会进入日志和 session。

## 7. AI Prompt 与问题解决记录

见 [`AI_PROMPTS_AND_PROBLEMS.md`](AI_PROMPTS_AND_PROBLEMS.md)。里面记录了：

- 开发时使用的关键 AI Prompt（需求拆解、架构、解析器、压缩、测试、UI）；
- 实际遇到的问题、定位过程、修复和验证；
- Runtime 系统提示词及设计取舍；
- 人工验证清单。

---

## 8. 代码仓库

已推送至 GitHub：

**<https://github.com/Arlood/guangchen>**

本地提交为 `main` 分支，远端跟踪 `origin/main`。仓库不会提交 `.env`、`data/` 或任何 Key。

---

## License

MIT

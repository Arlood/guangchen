# MiniAgent 的 Agent Loop 设计

MiniAgent 不依赖 LangGraph、OpenHands、OpenClaw 或任何 Agent 框架。主循环由 `agent/runtime.py` 中的 `AgentRuntime._loop` 直接实现，用 Python 标准库完成模型调用、协议解析、工具执行、会话落盘和错误恢复。

## 一轮对话的完整路径

1. **接收输入**：HTTP API 或 CLI 把用户文本交给 `AgentRuntime.run`，Runtime 获取该 session 的互斥锁并写入 user 消息。
2. **组装上下文**：`ContextBuilder` 放入系统指令、工具 Schema、滚动摘要、工作记忆和最近逐字消息。若超出 token 预算，先把最老完整轮次折叠进摘要。
3. **调用模型**：模型必须返回单 JSON 对象。`parse_agent_turn` 提取 `thought`，以及 `tool_call` 或 `final`。
4. **决策分支**：
   - 有 `final`：持久化 assistant 消息，结束本轮。
   - 有 `tool_call`：写入决策，交给 `ToolRegistry` 做 Schema 校验并执行。
5. **工具观察**：工具结果以 `TOOL_RESULT` 数据消息加入会话，继续循环；失败也会作为结构化观察返回模型，而不是让进程崩溃。
6. **终止条件**：得到最终回答、达到最大决策轮次、模型连续输出不可解析、或模型/工具发生不可恢复错误。

## 为什么要自定义 JSON 协议

使用纯文本 JSON 协议可以清楚地展示“解析 LLM 输出”这一要求，不把关键流程藏在某个供应商的 tool calling SDK 里。协议同时约束：

- 每轮只能有一个终止动作：`final` 或一个 `tool_call`；
- `thought` 与行动分开存储，UI 可以折叠展示思考摘要；
- 工具参数必须是对象，并由本地 JSON Schema 子集校验；
- 模型输出被 Markdown 代码围栏包裹时，解析器仍能容忍。

## 最大轮次与异常

`AGENT_MAX_STEPS`（默认 8）限制单轮用户消息内的模型决策次数。解析失败也会消耗一步，并最多重试 `AGENT_MAX_PARSE_FAILURES` 次。模型 API 失败会转成用户可见的错误消息；工具参数错误会回传给模型，允许它自行修正参数。所有步骤写入 `data/logs/agent.jsonl` 并随 API 响应返回当前轮 trace。

## 工具清单

- `calculator`：手写 tokenizer 和递归下降解析器，不使用 eval。
- `search`：本地知识库 mock 检索。
- `read_docs`：白名单路径读取 Markdown 文档。
- `todo`：按 session 隔离的持久化待办。
- `weather`：确定性的离线模拟天气。
- `recall_memory`：检索当前会话完整历史原文。

工具只通过 `ToolRegistry` 注册，新增工具需要提供名称、描述、参数 Schema 和 handler。

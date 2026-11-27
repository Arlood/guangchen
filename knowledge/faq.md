# 常见问题与限制

## 如何配置模型？

复制 `.env.example` 为 `.env`，设置 `AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_LLM_MODEL`。任何兼容 OpenAI Chat Completions 的服务都可以。Key 不会写进代码，`.env` 已被 `.gitignore` 忽略。

## 为什么没有安装 Agent 框架？

这是题目要求：核心 Agent Runtime 从零实现。项目仅使用 Python 标准库。模型 HTTP 调用由 `urllib` 完成，工具 Schema 校验、上下文压缩、会话持久化、HTTP 服务和 Web UI 均为自研。

## 天气与搜索是真实数据吗？

不是。`weather` 是确定性的离线模拟数据；`search` 是本地知识库的 mock 检索。Agent 的输出会明确标注这一点。生产环境可替换为真实 API，但需要新增凭据管理。

## todo 会不会在不同窗口串掉？

不会。每个 session 的待办文件独立，窗口通过 URL 的 `?session=<id>` 绑定会话。一个窗口新建会话或切换会话不会影响另一个。Web UI 的“新窗口”按钮会在独立浏览器窗口打开当前会话，两个窗口共享同一会话时会串行处理消息。

## 最大轮次是什么意思？

每次用户消息最多进行 `AGENT_MAX_STEPS` 次模型决策。一次工具调用后模型继续决策会消耗下一步。达到上限时 Runtime 会返回明确的提示，而不是无限循环。

## 服务为什么只监听 127.0.0.1？

默认是本机演示，不暴露到公网。要给别人访问请自行加认证、TLS 和反向代理；不要直接把没有鉴权的服务绑定到公网。当前项目没有多用户账号体系，用户 A/B 由前端会话区分，不等同于生产级鉴权。

## 如何运行测试？

在项目根目录执行 `python -m unittest discover -s tests -v`。测试使用脚本化的假 LLM，不需要网络或 API Key。

/* global window, document, fetch, URL, Intl, AbortController */
(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const els = {
    sidebar: $("#sidebar"),
    sidebarScrim: $("#sidebar-scrim"),
    todoScrim: $("#todo-scrim"),
    todoRail: $("#todo-rail"),
    menuToggle: $("#menu-toggle"),
    closeTodos: $("#close-todos"),
    toggleTodos: $("#toggle-todos"),
    newSession: $("#new-session"),
    sessionList: $("#session-list"),
    sessionCount: $("#session-count"),
    title: $("#chat-title"),
    meta: $("#chat-meta"),
    conversation: $("#conversation"),
    composer: $("#composer"),
    input: $("#message-input"),
    send: $("#send-btn"),
    runStatus: $("#run-status"),
    runStatusText: $("#run-status-text"),
    memory: $("#memory-label"),
    todos: $("#todo-list"),
    todoPending: $("#todo-pending"),
    todoDone: $("#todo-done"),
    refreshTodos: $("#refresh-todos"),
    rename: $("#rename-session"),
    remove: $("#delete-session"),
    exportSession: $("#export-session"),
    openWindow: $("#open-window"),
    configBanner: $("#config-banner"),
    bannerTitle: $("#banner-title"),
    bannerText: $("#banner-text"),
    toast: $("#toast"),
    modelDot: $("#model-dot"),
    modelName: $("#model-name"),
    modelBadge: $("#model-badge"),
    toolCount: $("#tool-count"),
    loading: $("#loading-state"),
  };

  const state = {
    sessions: [],
    currentId: null,
    session: null,
    todos: { items: [], counts: { pending: 0, done: 0, total: 0 } },
    health: null,
    sending: false,
    loadToken: 0,
    toastTimer: null,
    statusTimer: null,
    statusIndex: 0,
    lastContext: null,
  };

  const TOOL_META = {
    calculator: { glyph: "ƒ", label: "calculator", hint: "安全算术" },
    search: { glyph: "⌕", label: "search", hint: "本地知识库" },
    read_docs: { glyph: "▤", label: "read_docs", hint: "读取文档" },
    todo: { glyph: "✓", label: "todo", hint: "会话待办" },
    weather: { glyph: "☁", label: "weather", hint: "模拟天气" },
    recall_memory: { glyph: "↺", label: "recall_memory", hint: "历史召回" },
  };

  const RUN_STATUS = [
    "Agent 正在理解问题",
    "Agent 正在判断是否需要工具",
    "Agent 正在整理工具结果",
    "Agent 正在生成回答",
  ];

  class ApiError extends Error {
    constructor(message, code) {
      super(message);
      this.name = "ApiError";
      this.code = code;
    }
  }

  async function api(path, options = {}) {
    const init = { method: "GET", credentials: "same-origin", ...options };
    if (init.body && typeof init.body !== "string") {
      init.headers = { "Content-Type": "application/json", ...(init.headers || {}) };
      init.body = JSON.stringify(init.body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch (error) {
      throw new ApiError("无法连接本地服务，请确认服务仍在运行。", "network_error");
    }
    let data = null;
    const text = await response.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (error) {
        throw new ApiError(`服务返回了非 JSON 响应（HTTP ${response.status}）。`, "bad_response");
      }
    }
    if (!response.ok) {
      const detail = data && data.error ? data.error : {};
      throw new ApiError(detail.message || `请求失败（HTTP ${response.status}）`, detail.code || "http_error");
    }
    return data || {};
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function showToast(message, variant = "normal") {
    window.clearTimeout(state.toastTimer);
    els.toast.textContent = message;
    els.toast.className = `toast show${variant === "error" ? " error" : ""}`;
    state.toastTimer = window.setTimeout(() => {
      els.toast.className = "toast";
    }, 3800);
  }

  function formatJSON(value) {
    try {
      const text = JSON.stringify(value, null, 2);
      return text === undefined ? String(value) : text;
    } catch (error) {
      return String(value);
    }
  }

  function truncate(value, limit = 80) {
    const text = typeof value === "string" ? value : formatJSON(value);
    return text.length > limit ? `${text.slice(0, limit)}…` : text;
  }

  function relativeTime(iso) {
    if (!iso) return "";
    const time = new Date(iso);
    if (Number.isNaN(time.getTime())) return "";
    const diff = Date.now() - time.getTime();
    if (diff < 45_000) return "刚刚";
    if (diff < 3_600_000) return `${Math.max(1, Math.floor(diff / 60_000))} 分钟前`;
    if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)} 小时前`;
    if (diff < 7 * 86_400_000) return `${Math.floor(diff / 86_400_000)} 天前`;
    return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit" }).format(time);
  }

  function clockTime(iso) {
    if (!iso) return "";
    const time = new Date(iso);
    if (Number.isNaN(time.getTime())) return "";
    return new Intl.DateTimeFormat("zh-CN", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(time);
  }

  function setUrlSession(id) {
    const url = new URL(window.location.href);
    if (id) url.searchParams.set("session", id);
    else url.searchParams.delete("session");
    window.history.replaceState(null, "", url.toString());
  }

  // ------------------------------------------------------------------ health

  async function loadHealth() {
    try {
      state.health = await api("/api/health");
      renderHealth();
    } catch (error) {
      els.modelName.textContent = "服务不可用";
      els.modelBadge.textContent = "OFFLINE";
      els.modelDot.className = "status-dot error";
      els.toolCount.textContent = "无法读取工具列表";
      showBanner("本地服务不可用", "请确认 `python -m agent server` 正在运行，然后刷新页面。");
    }
  }

  function renderHealth() {
    const health = state.health;
    if (!health) return;
    const llm = health.llm || {};
    const configured = Boolean(llm.configured);
    const mock = Boolean(llm.mock);
    els.modelName.textContent = mock ? (llm.active || "mock-rules") : (llm.model || llm.active || "unknown");
    els.modelBadge.textContent = mock ? "MOCK" : (llm.provider || "LLM").toUpperCase();
    els.modelBadge.className = `model-badge${mock ? " mock" : ""}`;
    els.modelDot.className = `status-dot ${configured ? "ok" : "error"}`;
    els.toolCount.textContent = `${(health.tools || []).length} 个工具已注册`;

    if (mock) {
      showBanner(
        "离线 Mock 演示模式",
        "当前使用规则匹配的演示模型，只用于验证工具循环和界面，不代表真实 LLM 能力。配置 AGENT_LLM_API_KEY 后重启即可切换真实模型。",
      );
    } else if (!configured) {
      showBanner(
        "尚未配置模型",
        "把 .env.example 复制为 .env，填写 AGENT_LLM_API_KEY 与 AGENT_LLM_MODEL 后重启服务。Key 只从环境变量读取，不会写入日志或页面。",
      );
    }
  }

  function showBanner(title, text) {
    els.bannerTitle.textContent = title;
    els.bannerText.textContent = text;
    els.configBanner.hidden = false;
  }

  // ---------------------------------------------------------------- sessions

  async function refreshSessions() {
    const data = await api("/api/sessions");
    state.sessions = data.sessions || [];
    els.sessionCount.textContent = String(state.sessions.length);
    renderSessionList();
  }

  function renderSessionList() {
    clear(els.sessionList);
    if (!state.sessions.length) {
      els.sessionList.append(el("p", "session-empty", "还没有会话。点击上方按钮开始第一次对话。"));
      return;
    }
    state.sessions.forEach((session, index) => {
      const button = el("button", "session-item");
      button.type = "button";
      if (session.id === state.currentId) {
        button.classList.add("active");
        button.setAttribute("aria-current", "page");
      }
      button.title = session.title;

      const glyph = el("span", "session-glyph", String(index + 1).padStart(2, "0"));
      const copy = el("span", "session-item-copy");
      const title = el("span", "session-item-title", session.title);
      const meta = el("span", "session-item-meta", `${relativeTime(session.updated_at)} · ${session.turn_count || 0} 轮`);
      copy.append(title, meta);
      button.append(glyph, copy);
      button.addEventListener("click", () => {
        if (state.sending) {
          showToast("请等待当前回复完成后再切换会话。");
          return;
        }
        closeSidebar();
        if (session.id !== state.currentId) void selectSession(session.id);
      });
      els.sessionList.append(button);
    });
  }

  async function selectSession(id) {
    if (!id) return;
    const token = ++state.loadToken;
    state.currentId = id;
    setUrlSession(id);
    renderSessionList();
    showLoading();
    try {
      const data = await api(`/api/sessions/${encodeURIComponent(id)}`);
      if (token !== state.loadToken) return;
      state.session = data.session;
      state.todos = data.todos || { items: [], counts: { pending: 0, done: 0, total: 0 } };
      state.lastContext = null;
      renderAll();
      setUrlSession(id);
    } catch (error) {
      if (token !== state.loadToken) return;
      state.session = null;
      state.currentId = null;
      setUrlSession(null);
      showToast(error.message, "error");
      showEmptyState();
      updateHeader();
      await refreshSessions().catch(() => {});
    }
  }

  async function createSession({ focus = true } = {}) {
    if (state.sending) {
      showToast("请等待当前回复完成。");
      return;
    }
    try {
      const data = await api("/api/sessions", { method: "POST", body: {} });
      await refreshSessions();
      await selectSession(data.session.id);
      if (focus) els.input.focus();
    } catch (error) {
      showToast(error.message, "error");
    }
  }

  async function deleteCurrentSession() {
    if (!state.currentId || state.sending) return;
    const title = state.session ? state.session.title : "当前会话";
    if (!window.confirm(`确定删除「${title}」吗？此操作不可撤销。`)) return;
    try {
      await api(`/api/sessions/${encodeURIComponent(state.currentId)}`, { method: "DELETE" });
      const deleted = state.currentId;
      state.currentId = null;
      state.session = null;
      state.todos = { items: [], counts: { pending: 0, done: 0, total: 0 } };
      await refreshSessions();
      const next = state.sessions.find((session) => session.id !== deleted);
      if (next) await selectSession(next.id);
      else await createSession({ focus: false });
      showToast("会话已删除");
    } catch (error) {
      showToast(error.message, "error");
    }
  }

  async function renameCurrentSession() {
    if (!state.session || state.sending) return;
    const nextTitle = window.prompt("会话名称", state.session.title);
    if (nextTitle === null) return;
    const title = nextTitle.trim();
    if (!title) {
      showToast("会话名称不能为空。", "error");
      return;
    }
    try {
      const data = await api(`/api/sessions/${encodeURIComponent(state.currentId)}`, {
        method: "PATCH",
        body: { title },
      });
      state.session = data.session;
      state.todos = data.todos || state.todos;
      updateHeader();
      updateDocumentTitle();
      await refreshSessions();
      renderTodos();
      showToast("会话已重命名");
    } catch (error) {
      showToast(error.message, "error");
    }
  }

  function exportSession() {
    if (!state.currentId) return;
    const link = document.createElement("a");
    link.href = `/api/sessions/${encodeURIComponent(state.currentId)}/export`;
    link.download = "";
    document.body.append(link);
    link.click();
    link.remove();
  }

  function openInNewWindow() {
    if (!state.currentId) return;
    window.open(`/?session=${encodeURIComponent(state.currentId)}`, "_blank", "noopener");
  }

  // -------------------------------------------------------------------- chat

  function showLoading() {
    clear(els.conversation);
    const wrap = el("div", "loading-state");
    wrap.append(el("span", "loader-orbit"), el("p", null, "正在载入会话…"));
    els.conversation.append(wrap);
  }

  function renderAll() {
    updateHeader();
    renderConversation({ scroll: true });
    renderTodos();
    updateComposer();
    updateDocumentTitle();
  }

  function updateHeader() {
    const session = state.session;
    if (!session) {
      els.title.textContent = "新会话";
      els.meta.textContent = "准备开始";
      els.memory.textContent = "上下文就绪";
      [els.rename, els.remove, els.exportSession, els.openWindow].forEach((button) => {
        button.disabled = true;
      });
      return;
    }
    els.title.textContent = session.title;
    const memory = session.memory || {};
    const parts = [`${session.message_count || 0} 条消息`];
    if (memory.compressed_events > 0) parts.push(`已压缩 ${memory.compressed_events} 条历史`);
    parts.push(`更新于 ${relativeTime(session.updated_at)}`);
    els.meta.textContent = parts.join(" · ");
    if (state.lastContext) {
      els.memory.textContent = `本次上下文 ≈ ${state.lastContext.estimated_tokens || 0} tokens`;
    } else if (memory.compressed_events > 0) {
      els.memory.textContent = `较早记忆已压缩 · ${memory.summary_chars || 0} 字摘要`;
    } else {
      els.memory.textContent = `上下文 ${session.message_count || 0} 条消息`;
    }
    [els.rename, els.remove, els.exportSession, els.openWindow].forEach((button) => {
      button.disabled = false;
    });
  }

  function updateDocumentTitle() {
    document.title = state.session
      ? `${state.session.title} · 光尘 MiniAgent`
      : "光尘 MiniAgent";
  }

  function scrollToBottom() {
    els.conversation.scrollTop = els.conversation.scrollHeight;
  }

  function isNearBottom() {
    const gap = els.conversation.scrollHeight - els.conversation.scrollTop - els.conversation.clientHeight;
    return gap < 140;
  }

  function renderConversation({ scroll = false } = {}) {
    const stick = scroll || isNearBottom();
    clear(els.conversation);
    const messages = state.session && Array.isArray(state.session.messages) ? state.session.messages : [];
    const visible = messages.filter((message) => {
      if (message.role === "system") return false;
      if (message.role === "assistant" && message.kind === "invalid_output") return false;
      return true;
    });
    if (!visible.length) {
      showEmptyState();
      return;
    }

    for (let index = 0; index < visible.length; index += 1) {
      const message = visible[index];
      if (message.role === "user") {
        els.conversation.append(buildUserMessage(message));
      } else if (message.role === "assistant" && message.kind === "tool_call") {
        const next = visible[index + 1];
        const result = next && next.role === "tool" ? next : null;
        els.conversation.append(buildToolCard(message, result));
        if (result) index += 1;
      } else if (message.role === "assistant") {
        els.conversation.append(buildAssistantMessage(message));
      }
    }

    if (state.sending) {
      const typing = el("div", "typing-card");
      typing.append(el("span", "typing-shimmer"), el("span", null, "Agent 正在执行循环…"));
      els.conversation.append(typing);
    }
    if (stick) window.requestAnimationFrame(scrollToBottom);
  }

  function showEmptyState() {
    clear(els.conversation);
    const template = $("#empty-template");
    if (!template) return;
    const fragment = template.content.cloneNode(true);
    $$(".suggestions button", fragment).forEach((button) => {
      button.addEventListener("click", () => {
        const prompt = button.getAttribute("data-prompt");
        if (prompt) void sendMessage(prompt);
      });
    });
    els.conversation.append(fragment);
  }

  function buildUserMessage(message) {
    const wrapper = el("div", "message user");
    const inner = el("div", "user-wrap");
    const bubble = el("div", "user-bubble", message.content || "");
    const stamp = el(
      "div",
      "message-stamp",
      `${clockTime(message.created_at)}${message.turn ? ` · TURN ${String(message.turn).padStart(2, "0")}` : ""}`,
    );
    inner.append(bubble, stamp);
    wrapper.append(inner);
    return wrapper;
  }

  function buildAssistantMessage(message) {
    const isError = message.kind === "error";
    const wrapper = el("div", "message assistant");
    wrapper.append(el("div", "assistant-avatar", "光"));
    const body = el("div", "assistant-body");
    body.append(el("div", "assistant-name", `MINIAGENT · TURN ${String(message.turn || 1).padStart(2, "0")}`));
    if (isError) {
      body.append(el("div", "error-answer", message.content || "本次执行失败。"));
    } else {
      body.append(renderMarkdown(message.content || ""));
    }
    if (message.thought) {
      const details = el("details", "thought");
      details.append(el("summary", null, "思考摘要"), el("p", "thought-body", message.thought));
      body.append(details);
    }
    wrapper.append(body);
    return wrapper;
  }

  function buildToolCard(callMessage, resultMessage) {
    const call = callMessage.tool_call || {};
    const name = call.name || "tool";
    const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
    const result = resultMessage && resultMessage.tool_result ? resultMessage.tool_result : null;
    const ok = Boolean(result && result.ok);
    const meta = TOOL_META[name] || { glyph: "◇", label: name, hint: "Tool" };

    const card = el("article", "tool-card");
    const head = el("div", "tool-card-head");
    head.append(
      el("span", "tool-icon", meta.glyph),
      el("span", "tool-title", meta.label),
    );
    head.lastChild.append(el("span", null, `  ${meta.hint}`));
    if (result) {
      head.append(el("span", `tool-status ${ok ? "ok" : "error"}`, ok ? "SUCCESS" : "FAILED"));
      if (typeof result.duration_ms === "number") {
        head.append(el("span", "tool-duration", `${result.duration_ms.toFixed(0)}ms`));
      }
    } else {
      head.append(el("span", "tool-status", "RUNNING"));
    }
    card.append(head);

    const body = el("div", "tool-card-body");
    const argKeys = Object.keys(args);
    if (argKeys.length) {
      const kv = el("dl", "tool-kv");
      argKeys.forEach((key) => {
        kv.append(el("dt", null, key));
        const value = typeof args[key] === "string" ? args[key] : formatJSON(args[key]).replace(/\n/g, " ");
        kv.append(el("dd", null, truncate(value, 110)));
      });
      body.append(kv);
    }

    if (result) {
      if (!result.ok) {
        const message = result.error || (result.content && result.content.error) || "工具执行失败";
        body.append(el("p", "tool-error-line", String(message)));
      }
      const details = el("details");
      if (!result.ok) details.open = true;
      details.append(el("summary", null, `查看工具返回${result.content ? "" : ""}`));
      const pre = el("pre");
      const content = result.ok ? result.content : (result.error || result.content);
      pre.textContent = formatJSON(content);
      details.append(pre);
      body.append(details);
    }
    card.append(body);

    if (callMessage.thought) {
      const thought = el("details", "thought");
      thought.append(el("summary", null, "思考摘要"), el("p", "thought-body", callMessage.thought));
      body.append(thought);
    }
    return card;
  }

  // ---------------------------------------------------------------- markdown

  function appendInline(parent, text) {
    const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^\s)]+\))/g;
    let lastIndex = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**")) {
        parent.append(el("strong", null, token.slice(2, -2)));
      } else if (token.startsWith("`")) {
        parent.append(el("code", null, token.slice(1, -1)));
      } else {
        const linkMatch = /^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(token);
        if (linkMatch) {
          const link = el("a", null, linkMatch[1]);
          link.href = linkMatch[2];
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          parent.append(link);
        } else {
          parent.append(document.createTextNode(token));
        }
      }
      lastIndex = pattern.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.append(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderMarkdown(text) {
    const article = el("article", "answer");
    const lines = String(text).replace(/\r\n/g, "\n").split("\n");
    let paragraph = [];
    let list = null;
    let listType = null;

    const flushParagraph = () => {
      if (!paragraph.length) return;
      const p = el("p");
      appendInline(p, paragraph.join(" "));
      article.append(p);
      paragraph = [];
    };
    const flushList = () => {
      list = null;
      listType = null;
    };

    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index];
      if (/^```/.test(line.trim())) {
        flushParagraph();
        flushList();
        const language = line.trim().slice(3).trim();
        const codeLines = [];
        index += 1;
        while (index < lines.length && !/^```/.test(lines[index].trim())) {
          codeLines.push(lines[index]);
          index += 1;
        }
        const pre = el("pre");
        const code = el("code", language ? `language-${language}` : null, codeLines.join("\n"));
        pre.append(code);
        article.append(pre);
        continue;
      }
      if (!line.trim()) {
        flushParagraph();
        flushList();
        continue;
      }
      const heading = /^(#{1,3})\s+(.*)$/.exec(line);
      if (heading) {
        flushParagraph();
        flushList();
        const level = heading[1].length;
        const node = el(`h${level}`);
        appendInline(node, heading[2]);
        article.append(node);
        continue;
      }
      if (/^([-*_])\1{2,}\s*$/.test(line.trim())) {
        flushParagraph();
        flushList();
        article.append(el("hr"));
        continue;
      }
      const bullet = /^[-*]\s+(.*)$/.exec(line);
      const ordered = /^\d+[.)]\s+(.*)$/.exec(line);
      if (bullet || ordered) {
        flushParagraph();
        const desired = bullet ? "ul" : "ol";
        if (!list || listType !== desired) {
          list = el(desired);
          listType = desired;
          article.append(list);
        }
        const li = el("li");
        appendInline(li, (bullet || ordered)[1]);
        list.append(li);
        continue;
      }
      const quote = /^>\s?(.*)$/.exec(line);
      if (quote) {
        flushParagraph();
        flushList();
        const block = el("blockquote");
        appendInline(block, quote[1]);
        article.append(block);
        continue;
      }
      flushList();
      paragraph.push(line);
    }
    flushParagraph();
    return article;
  }

  // -------------------------------------------------------------------- todo

  function renderTodos() {
    const items = (state.todos && state.todos.items) || [];
    const counts = (state.todos && state.todos.counts) || {};
    els.todoPending.textContent = String(counts.pending ?? items.filter((item) => item.status !== "done").length);
    els.todoDone.textContent = String(counts.done ?? items.filter((item) => item.status === "done").length);
    clear(els.todos);
    if (!items.length) {
      els.todos.append(el("p", "todo-empty", "还没有待办。对 Agent 说「记一条待办：周五交周报」，它就会出现在这里。"));
      return;
    }
    const ordered = [...items].sort((a, b) => {
      const doneA = a.status === "done" ? 1 : 0;
      const doneB = b.status === "done" ? 1 : 0;
      return doneA - doneB || Number(a.id) - Number(b.id);
    });
    ordered.forEach((item) => {
      const done = item.status === "done";
      const row = el("div", `todo-item${done ? " done" : ""}`);
      const check = el("span", "todo-check", "✓");
      const copy = el("div", "todo-copy");
      copy.append(el("div", "todo-text", item.text));
      copy.append(el("div", "todo-meta", `#${item.id} · ${done ? "DONE" : "PENDING"}`));
      row.append(check, copy);
      els.todos.append(row);
    });
  }

  async function refreshTodos() {
    if (!state.currentId) return;
    try {
      const data = await api(`/api/sessions/${encodeURIComponent(state.currentId)}/todos`);
      state.todos = data;
      renderTodos();
      showToast("待办已刷新");
    } catch (error) {
      showToast(error.message, "error");
    }
  }

  // --------------------------------------------------------------- sending

  function startRunStatus() {
    window.clearInterval(state.statusTimer);
    state.statusIndex = 0;
    els.runStatus.hidden = false;
    els.runStatusText.textContent = RUN_STATUS[0];
    state.statusTimer = window.setInterval(() => {
      state.statusIndex = (state.statusIndex + 1) % RUN_STATUS.length;
      els.runStatusText.textContent = RUN_STATUS[state.statusIndex];
    }, 2200);
  }

  function stopRunStatus() {
    window.clearInterval(state.statusTimer);
    state.statusTimer = null;
    els.runStatus.hidden = true;
  }

  function updateComposer() {
    const value = els.input.value;
    els.send.disabled = state.sending || !state.currentId || !value.trim();
    els.input.disabled = state.sending || !state.currentId;
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 172)}px`;
  }

  async function sendMessage(rawText) {
    const text = String(rawText || "").trim();
    if (!text || state.sending || !state.currentId) return;
    if (text.length > 8000) {
      showToast("消息不能超过 8000 字符。", "error");
      return;
    }
    state.sending = true;
    state.lastContext = null;
    const previousMessages = state.session && Array.isArray(state.session.messages)
      ? state.session.messages.slice()
      : [];
    if (state.session) {
      state.session = {
        ...state.session,
        messages: previousMessages.concat({
          id: "local",
          role: "user",
          kind: "user",
          content: text,
          thought: "",
          tool_call: null,
          tool_result: null,
          created_at: new Date().toISOString(),
          turn: (state.session.turn_count || 0) + 1,
        }),
      };
    }
    els.input.value = "";
    updateComposer();
    renderConversation({ scroll: true });
    startRunStatus();

    try {
      const data = await api(`/api/sessions/${encodeURIComponent(state.currentId)}/messages`, {
        method: "POST",
        body: { text },
      });
      if (data.session) {
        state.session = data.session;
        state.todos = data.todos || state.todos;
        state.lastContext = data.run && data.run.context ? data.run.context : null;
        renderAll();
      }
      if (data.run && !data.run.ok) {
        const message = data.run.error ? data.run.error.message : "本次执行未完成";
        showToast(message, "error");
      }
      await refreshSessions().catch(() => {});
    } catch (error) {
      showToast(error.message, "error");
      if (state.currentId) {
        await selectSession(state.currentId);
      }
    } finally {
      state.sending = false;
      stopRunStatus();
      // The in-flight typing card is rendered based on state.sending; render
      // once more after clearing the flag so it cannot outlive the response.
      renderConversation({ scroll: true });
      updateComposer();
      els.input.focus();
    }
  }

  // ------------------------------------------------------------------ layout

  function openSidebar() {
    closeTodos();
    els.sidebar.classList.add("open");
    els.sidebarScrim.hidden = false;
  }

  function closeSidebar() {
    els.sidebar.classList.remove("open");
    els.sidebarScrim.hidden = true;
  }

  function openTodos() {
    closeSidebar();
    els.todoRail.classList.add("open");
    els.todoScrim.hidden = false;
  }

  function closeTodos() {
    els.todoRail.classList.remove("open");
    els.todoScrim.hidden = true;
  }

  function bindEvents() {
    els.newSession.addEventListener("click", () => void createSession());
    els.menuToggle.addEventListener("click", openSidebar);
    els.sidebarScrim.addEventListener("click", closeSidebar);
    els.toggleTodos.addEventListener("click", openTodos);
    els.closeTodos.addEventListener("click", closeTodos);
    els.todoScrim.addEventListener("click", closeTodos);
    els.refreshTodos.addEventListener("click", () => void refreshTodos());
    els.rename.addEventListener("click", () => void renameCurrentSession());
    els.remove.addEventListener("click", () => void deleteCurrentSession());
    els.exportSession.addEventListener("click", exportSession);
    els.openWindow.addEventListener("click", openInNewWindow);
    els.composer.addEventListener("submit", (event) => {
      event.preventDefault();
      void sendMessage(els.input.value);
    });
    els.input.addEventListener("input", updateComposer);
    els.input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!els.send.disabled) void sendMessage(els.input.value);
      }
    });
    window.addEventListener("keydown", (event) => {
      const target = event.target;
      const typing = target instanceof HTMLElement && (
        target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable
      );
      if (event.key === "Escape") {
        closeSidebar();
        closeTodos();
      }
      if (!typing && !event.metaKey && !event.ctrlKey && !event.altKey && event.key.toLowerCase() === "n") {
        event.preventDefault();
        void createSession();
      }
    });
    window.addEventListener("beforeunload", stopRunStatus);
  }

  async function init() {
    bindEvents();
    updateComposer();
    await Promise.all([loadHealth(), refreshSessions().catch((error) => {
      showToast(error.message, "error");
    })]);

    const requested = new URLSearchParams(window.location.search).get("session");
    if (requested) {
      await selectSession(requested);
      if (state.session) return;
    }
    if (state.sessions.length) {
      await selectSession(state.sessions[0].id);
    } else {
      await createSession({ focus: false });
    }
    els.input.focus();
  }

  void init();
})();

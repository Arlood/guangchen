"""MiniAgent 命令行界面。

教学导读
========
CLI 与 Web 服务共用同一个 ``AgentApplication`` 和 Runtime，因此行为
一致。CLI 主要用于：

* 不想开浏览器时快速测试；
* 在服务器上排查模型/工具问题；
* 演示多 session 切换和 trace。

命令解析用标准库 argparse；交互循环用 input()，不引入 curses/Textual。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .app import AgentApplication
from .config import Config
from .errors import AgentError

_BANNER = """\
光尘 MiniAgent · 一个从零实现的 Agent Runtime
输入 /help 查看命令。Ctrl+C 或 /exit 退出。
"""

_HELP = """\
/sessions            列出会话
/new [标题]          新建会话并切换
/switch <id>         切换会话
/current             显示当前会话
/todos               查看当前会话待办
/trace on|off        显示/隐藏本轮工具 trace
/export [路径]       导出当前会话为 Markdown
/help                显示帮助
/exit                退出
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miniagent", description="Lightweight agent runtime")
    parser.add_argument("--session", help="启动时恢复的 session id")
    sub = parser.add_subparsers(dest="command")
    chat = sub.add_parser("chat", help="进入交互式对话（默认）")
    chat.add_argument("--session", help="恢复指定会话")
    server = sub.add_parser("server", help="启动 Web UI / HTTP API")
    server.add_argument("--host", default=None)
    server.add_argument("--port", type=int, default=None)
    sessions = sub.add_parser("sessions", help="列出会话")
    sessions.add_argument("--limit", type=int, default=50)
    show = sub.add_parser("show", help="显示会话消息")
    show.add_argument("session_id")
    sub.add_parser("tools", help="列出工具 Schema")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 总入口：根据 subcommand 分派。"""

    args = build_parser().parse_args(argv)
    config = Config.load()

    # server 子命令直接启动 Web 服务，不需要先构造交互 App。
    if args.command == "server":
        if args.host:
            config.host = args.host
        if args.port:
            config.port = args.port
        from .server import serve

        serve(config)
        return 0

    # 其余命令都需要完整应用（会话/工具/模型）。
    try:
        app = AgentApplication(config)
    except Exception as exc:  # noqa: BLE001
        print(f"初始化失败：{exc}", file=sys.stderr)
        return 1

    if args.command == "sessions":
        sessions = app.list_sessions()[: max(1, args.limit)]
        if not sessions:
            print("暂无会话。运行 `python -m agent chat` 开始。")
        for item in sessions:
            print(
                f"{item['id']}  {item['updated_at']}  "
                f"{item['message_count']:>3} msgs  {item['title']}"
            )
        return 0

    if args.command == "show":
        try:
            data = app.get_session(args.session_id)
        except AgentError as exc:
            print(f"{exc.message}", file=sys.stderr)
            return 1
        session = data["session"]
        print(f"# {session['title']} ({session['id']})")
        for message in session["messages"]:
            role = message.get("role")
            kind = message.get("kind")
            if role == "user":
                print(f"\n你：{message.get('content')}")
            elif role == "assistant" and kind == "final":
                print(f"\nAgent：{message.get('content')}")
            elif role == "assistant" and kind == "tool_call":
                call = message.get("tool_call") or {}
                print(f"\n  ↳ 调用 {call.get('name')} {call.get('arguments')}")
            elif role == "tool":
                result = message.get("tool_result") or {}
                print(f"  ↳ 结果 {'成功' if result.get('ok') else '失败'}")
            elif role == "assistant" and kind == "error":
                print(f"\n错误：{message.get('content')}")
        return 0

    if args.command == "tools":
        import json

        print(json.dumps(app.tools(), ensure_ascii=False, indent=2))
        return 0

    return _chat(app, session_id=getattr(args, "session", None))


def _chat(app: AgentApplication, *, session_id: str | None = None) -> int:
    """交互式对话循环；``/`` 开头的是本地命令，不发给模型。"""

    print(_BANNER)
    if session_id:
        try:
            data = app.get_session(session_id)
            current = data["session"]["id"]
            print(f"已恢复会话 {current}：{data['session']['title']}")
        except AgentError as exc:
            print(f"恢复会话失败：{exc.message}\n将创建新会话。")
            session_id = None
    if not session_id:
        data = app.create_session()
        current = data["session"]["id"]
        print(f"新会话：{current}")
    else:
        current = session_id

    show_trace = False
    while True:
        try:
            text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not text:
            continue
        if text.startswith("/"):
            command, _, argument = text.partition(" ")
            argument = argument.strip()
            if command == "/exit":
                return 0
            if command == "/help":
                print(_HELP)
            elif command == "/sessions":
                for item in app.list_sessions():
                    marker = "*" if item["id"] == current else " "
                    print(
                        f"{marker} {item['id']}  {item['updated_at']}  "
                        f"{item['title']}"
                    )
            elif command == "/new":
                data = app.create_session(argument or None)
                current = data["session"]["id"]
                print(f"已新建并切换：{current}（{data['session']['title']}）")
            elif command == "/switch":
                try:
                    data = app.get_session(argument)
                    current = data["session"]["id"]
                    print(f"已切换：{current}（{data['session']['title']}）")
                except AgentError as exc:
                    print(f"切换失败：{exc.message}")
            elif command == "/current":
                data = app.get_session(current)
                print(f"{current} · {data['session']['title']}")
            elif command == "/todos":
                todos = app.session_todos(current)
                if not todos["items"]:
                    print("当前没有待办。")
                for item in todos["items"]:
                    mark = "x" if item["status"] == "done" else " "
                    print(f"[{mark}] #{item['id']} {item['text']}")
            elif command == "/trace":
                show_trace = argument.lower() == "on"
                print(f"trace：{'on' if show_trace else 'off'}")
            elif command == "/export":
                filename, content = app.export_markdown(current)
                target = Path(argument) if argument else Path(filename)
                target.write_text(content, encoding="utf-8")
                print(f"已导出：{target.resolve()}")
            else:
                print("未知命令，输入 /help 查看帮助。")
            continue

        try:
            result, data = app.run(current, text)
        except AgentError as exc:
            print(f"错误：{exc.message}")
            continue
        print(f"\nAgent > {result.final}")
        if result.tool_calls:
            print(
                "  "
                + " · ".join(
                    f"{call['name']}{'✓' if call['ok'] else '✗'}"
                    for call in result.tool_calls
                )
            )
        if show_trace:
            for event in result.trace:
                detail = {
                    key: value
                    for key, value in event.items()
                    if key not in {"ts", "trace_id", "session_id", "seq"}
                }
                print(f"  [trace] {detail}")


def main_entry() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    main_entry()

"""零依赖 HTTP API 与静态 Web UI。

教学导读
========
这里用 Python 标准库的 ``http.server`` 实现一个最小 Web 服务：

* ``AgentHTTPServer`` 继承 ``ThreadingHTTPServer``，每个请求一个线程；
* ``AgentRequestHandler`` 处理 GET/POST/PATCH/DELETE；
* API 返回 JSON，前端由 ``agent/web/`` 下的静态文件提供；
* 所有异常都转换成结构化 JSON，浏览器不会看到 Python traceback。

为什么不用 Flask/FastAPI？
本项目要求“从零实现”，标准库足够展示路由、JSON 解析、错误码和
静态文件服务；生产项目再用成熟框架替换。

路由概览
--------
GET    /api/health
GET    /api/tools
GET    /api/sessions
POST   /api/sessions
GET    /api/sessions/<id>
PATCH  /api/sessions/<id>
DELETE /api/sessions/<id>
POST   /api/sessions/<id>/messages
GET    /api/sessions/<id>/todos
GET    /api/sessions/<id>/export
"""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

from .app import AgentApplication
from .config import Config
from .errors import AgentError

_WEB_DIR = Path(__file__).resolve().parent / "web"
_MAX_BODY = 1_000_000
_STATIC_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class AgentHTTPServer(ThreadingHTTPServer):
    """把应用实例挂到 server 上，供每个 request handler 访问。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: AgentApplication) -> None:
        self.app = app
        super().__init__(address, AgentRequestHandler)


class AgentRequestHandler(BaseHTTPRequestHandler):
    """单次 HTTP 请求处理器。

    每个方法签名由 BaseHTTPRequestHandler 约定（do_GET/do_POST...）。
    这里路由是手写的 if/elif，清晰展示 URL -> 方法 的映射；路由数量少时
    比引入框架更直观。
    """

    protocol_version = "HTTP/1.1"
    server_version = "MiniAgent/0.1"

    @property
    def app(self) -> AgentApplication:
        return self.server.app  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ verbs

    def do_GET(self) -> None:  # noqa: N802
        # 去掉 query string，把 /api/sessions/<id> 拆成 ["api","sessions",id]。
        # 先 split 再 unquote，避免 %2F 被解码成路径分隔符后改变路由结构。
        parsed = urlparse(self.path)
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        try:
            if not parts:
                self._serve_static("index.html")
            elif parts[0] == "static" and len(parts) == 2:
                self._serve_static(parts[1])
            elif parts[0] == "favicon.svg":
                self._serve_static("favicon.svg")
            elif parts[:2] == ["api", "health"]:
                self._json(HTTPStatus.OK, self.app.health())
            elif parts[:2] == ["api", "tools"]:
                self._json(HTTPStatus.OK, {"tools": self.app.tools()})
            elif parts[:2] == ["api", "sessions"]:
                if len(parts) == 2:
                    self._json(
                        HTTPStatus.OK, {"sessions": self.app.list_sessions()}
                    )
                elif len(parts) == 3:
                    self._json(HTTPStatus.OK, self.app.get_session(parts[2]))
                elif len(parts) == 4 and parts[3] == "todos":
                    self._json(HTTPStatus.OK, self.app.session_todos(parts[2]))
                elif len(parts) == 4 and parts[3] == "export":
                    filename, markdown = self.app.export_markdown(parts[2])
                    self._send(
                        HTTPStatus.OK,
                        markdown.encode("utf-8"),
                        "text/markdown; charset=utf-8",
                        {
                            "Content-Disposition": (
                                "attachment; filename*=UTF-8''"
                                + quote(filename, safe="")
                            )
                        },
                    )
                else:
                    self._not_found()
            else:
                self._not_found()
        except AgentError as exc:
            self._error(exc)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": {"code": "internal_error", "message": "服务器内部错误"}},
            )
            self.log_error("GET %s failed: %s", self.path, type(exc).__name__)

    def do_POST(self) -> None:  # noqa: N802
        parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
        try:
            if parts == ["api", "sessions"]:
                payload = self._read_json(allow_empty=True)
                title = payload.get("title") if isinstance(payload, dict) else None
                data = self.app.create_session(title if isinstance(title, str) else None)
                self._json(HTTPStatus.CREATED, data)
            elif len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "messages":
                payload = self._read_json()
                text = payload.get("text") if isinstance(payload, dict) else None
                if not isinstance(text, str):
                    raise AgentError("请求体必须包含字符串字段 text")

                # 这是 Agent 的唯一“对话入口”：把文本交给 Runtime，
                # 拿回本轮结果 + 更新后的完整 session。
                # 注意即使 run.ok=False，HTTP 仍是 200；这是“已成功处理的
                # 业务失败”，前端需要展示错误卡，而不是当成网络错误。
                result, data = self.app.run(parts[2], text)
                self._json(
                    HTTPStatus.OK,
                    {"ok": result.ok, "run": result.to_dict(), "session": data["session"], "todos": data["todos"]},
                )
            else:
                self._not_found()
        except AgentError as exc:
            self._error(exc)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": {"code": "internal_error", "message": "服务器内部错误"}},
            )
            self.log_error("POST %s failed: %s", self.path, type(exc).__name__)

    def do_PATCH(self) -> None:  # noqa: N802
        parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
        try:
            if len(parts) == 3 and parts[:2] == ["api", "sessions"]:
                payload = self._read_json()
                title = payload.get("title") if isinstance(payload, dict) else None
                if not isinstance(title, str):
                    raise AgentError("请求体必须包含字符串字段 title")
                self._json(HTTPStatus.OK, self.app.rename_session(parts[2], title))
            else:
                self._not_found()
        except AgentError as exc:
            self._error(exc)
        except Exception as exc:  # noqa: BLE001
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": {"code": "internal_error", "message": "服务器内部错误"}},
            )
            self.log_error("PATCH %s failed: %s", self.path, type(exc).__name__)

    def do_DELETE(self) -> None:  # noqa: N802
        parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
        try:
            if len(parts) == 3 and parts[:2] == ["api", "sessions"]:
                self.app.delete_session(parts[2])
                self._json(HTTPStatus.OK, {"ok": True})
            else:
                self._not_found()
        except AgentError as exc:
            self._error(exc)
        except Exception as exc:  # noqa: BLE001
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": {"code": "internal_error", "message": "服务器内部错误"}},
            )
            self.log_error("DELETE %s failed: %s", self.path, type(exc).__name__)

    # ---------------------------------------------------------------- helpers

    def _read_json(self, *, allow_empty: bool = False) -> dict[str, Any]:
        """读取并校验请求体，限制大小和类型。

        标准库不会自动帮我们解析 JSON，也不会限制 body 大小。这里显式：
        * 读取 Content-Length；
        * 拒绝负数/超大/缺少 body；
        * 只接受 UTF-8 JSON 对象。
        """

        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise AgentError("Content-Length 不合法") from exc
        if length < 0 or length > _MAX_BODY:
            raise AgentError("请求体过大")
        if length == 0:
            if allow_empty:
                return {}
            raise AgentError("请求体不能为空")

        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentError("请求体必须是 UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise AgentError("请求体必须是 JSON 对象")
        return payload

    def _serve_static(self, name: str) -> None:
        """安全地提供 agent/web 下的静态文件。

        双重保护：文件名白名单正则 + resolve 后 relative_to，确保
        ``/static/../agent/server.py`` 之类的路径无法读取源码。
        """

        if not _STATIC_RE.fullmatch(name):
            self._not_found()
            return
        path = (_WEB_DIR / name).resolve()
        try:
            path.relative_to(_WEB_DIR.resolve())
        except ValueError:
            self._not_found()
            return
        if not path.is_file():
            self._not_found()
            return
        if name == "index.html":
            content_type = "text/html; charset=utf-8"
        else:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self._send(HTTPStatus.OK, data, content_type, {"Cache-Control": "no-cache"})

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        """统一 JSON 响应；API 数据不允许浏览器缓存。"""

        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(
            status,
            body,
            "application/json; charset=utf-8",
            {"Cache-Control": "no-store"},
        )

    def _error(self, exc: AgentError) -> None:
        """把业务异常映射成对应 HTTP 状态码 + 结构化错误体。"""

        status = int(getattr(exc, "http_status", 400))
        self._json(status, {"ok": False, "error": exc.to_dict()})

    def _not_found(self) -> None:
        self._json(
            HTTPStatus.NOT_FOUND,
            {"ok": False, "error": {"code": "not_found", "message": "接口或资源不存在"}},
        )

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """写出响应头和 body。

        安全头说明：
        * nosniff：禁止浏览器猜测 MIME，降低脚本注入风险；
        * CSP：只允许加载本站脚本，禁止 inline script / 外部资源；
        * no-referrer：跨站跳转不携带来源 URL。
        """

        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'",
        )
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep request logs concise and never include headers or bodies.
        print(f"[http] {self.address_string()} {format % args}")


def create_server(
    app: AgentApplication,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> AgentHTTPServer:
    """工厂函数：测试可以传 port=0，让操作系统分配随机空闲端口。"""

    return AgentHTTPServer((host, port), app)


def serve(config: Config) -> None:
    """启动 Web 服务，阻塞直到 Ctrl+C。"""

    app = AgentApplication(config)
    server = create_server(app, config.host, config.port)
    host, port = server.server_address[0], server.server_address[1]
    shown_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    print(f"光尘 MiniAgent 已启动：http://{shown_host}:{port}")
    print(
        f"模型：{getattr(app.llm, 'name', 'unknown')} · "
        f"LLM 配置：{'OK' if app.llm_configured else '缺少 API Key（页面仍可打开）'}"
    )
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止…")
    finally:
        server.server_close()

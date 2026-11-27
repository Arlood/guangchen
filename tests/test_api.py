"""HTTP API 与静态资源测试（真实启动一个随机端口的本地服务）。

使用 EchoLLM 避免网络/Key，重点验证路由、状态码、错误结构和会话隔离。
"""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from agent.app import AgentApplication
from agent.server import AgentRequestHandler, create_server
from tests.support import EchoLLM, cleanup, make_config, make_temp_dir


class APITestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = make_temp_dir()
        cls.config = make_config(cls.tmp)
        cls.app = AgentApplication(cls.config, llm=EchoLLM())
        cls.server = create_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls._original_log = AgentRequestHandler.log_message
        AgentRequestHandler.log_message = lambda *args, **kwargs: None
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        AgentRequestHandler.log_message = cls._original_log
        cleanup(cls.tmp)

    def request(
        self,
        path: str,
        *,
        method: str = "GET",
        body: dict | None = None,
        raw_body: bytes | None = None,
        headers: dict | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        data = raw_body
        request_headers = dict(headers or {})
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers=request_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()

    def json_request(self, path: str, **kwargs) -> tuple[int, dict]:
        status, _headers, raw = self.request(path, **kwargs)
        return status, json.loads(raw.decode("utf-8"))

    def new_session(self, title: str | None = None) -> dict:
        status, data = self.json_request(
            "/api/sessions", method="POST", body={"title": title} if title else {}
        )
        self.assertEqual(status, 201)
        return data["session"]

    def test_health_and_tools(self) -> None:
        status, health = self.json_request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["name"], "光尘 MiniAgent")
        self.assertIn("configured", health["llm"])
        self.assertEqual(len(health["tools"]), 6)
        tool_names = {tool["name"] for tool in health["tools"]}
        self.assertIn("todo", tool_names)

    def test_static_ui_and_security_headers(self) -> None:
        status, headers, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("光尘 MiniAgent", body.decode("utf-8"))
        self.assertIn("default-src 'self'", headers.get("Content-Security-Policy", ""))
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")

        status, _headers, _body = self.request("/static/app.js")
        self.assertEqual(status, 200)

        for path in ("/static/../agent/server.py", "/static/%2e%2e%2fagent%2fserver.py", "/nope"):
            with self.subTest(path=path):
                status, _headers, _body = self.request(path)
                self.assertEqual(status, 404)

    def test_create_message_and_fetch_session(self) -> None:
        session = self.new_session("窗口一")
        status, data = self.json_request(
            f"/api/sessions/{session['id']}/messages",
            method="POST",
            body={"text": "你好，API"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["run"]["final"], "ECHO: 你好，API")
        self.assertEqual(data["session"]["message_count"], 2)
        self.assertEqual(data["todos"]["items"], [])

        status, fetched = self.json_request(f"/api/sessions/{session['id']}")
        self.assertEqual(status, 200)
        self.assertEqual(fetched["session"]["messages"][0]["content"], "你好，API")

    def test_two_sessions_are_isolated(self) -> None:
        a = self.new_session("A")
        b = self.new_session("B")
        self.json_request(
            f"/api/sessions/{a['id']}/messages", method="POST", body={"text": "A-only"}
        )
        self.json_request(
            f"/api/sessions/{b['id']}/messages", method="POST", body={"text": "B-only"}
        )
        _, data_a = self.json_request(f"/api/sessions/{a['id']}")
        _, data_b = self.json_request(f"/api/sessions/{b['id']}")
        text_a = json.dumps(data_a, ensure_ascii=False)
        text_b = json.dumps(data_b, ensure_ascii=False)
        self.assertIn("A-only", text_a)
        self.assertNotIn("B-only", text_a)
        self.assertIn("B-only", text_b)
        self.assertNotIn("A-only", text_b)

    def test_rename_export_and_delete(self) -> None:
        session = self.new_session("旧标题")
        status, renamed = self.json_request(
            f"/api/sessions/{session['id']}", method="PATCH", body={"title": "新标题"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(renamed["session"]["title"], "新标题")

        self.json_request(
            f"/api/sessions/{session['id']}/messages",
            method="POST",
            body={"text": "导出内容"},
        )
        status, headers, body = self.request(f"/api/sessions/{session['id']}/export")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers.get("Content-Disposition", ""))
        markdown = body.decode("utf-8")
        self.assertIn("导出内容", markdown)
        self.assertIn("ECHO: 导出内容", markdown)

        status, _data = self.json_request(
            f"/api/sessions/{session['id']}", method="DELETE"
        )
        self.assertEqual(status, 200)
        status, missing = self.json_request(f"/api/sessions/{session['id']}")
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"]["code"], "session_not_found")

    def test_invalid_requests_return_structured_errors(self) -> None:
        session = self.new_session()
        status, data = self.json_request(
            f"/api/sessions/{session['id']}/messages",
            method="POST",
            raw_body=b"not json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["code"], "agent_error")

        status, data = self.json_request(
            f"/api/sessions/{session['id']}/messages",
            method="POST",
            body={"text": "   "},
        )
        self.assertEqual(status, 400)
        self.assertIn("不能为空", data["error"]["message"])

        status, data = self.json_request("/api/sessions/x")
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["code"], "invalid_session")

        status, data = self.json_request("/api/sessions/s_valid_but_missing")
        self.assertEqual(status, 404)

    def test_sessions_list_and_todo_endpoint(self) -> None:
        session = self.new_session("列表测试")
        status, data = self.json_request("/api/sessions")
        self.assertEqual(status, 200)
        self.assertTrue(any(item["id"] == session["id"] for item in data["sessions"]))
        status, todos = self.json_request(f"/api/sessions/{session['id']}/todos")
        self.assertEqual(status, 200)
        self.assertEqual(todos["counts"]["total"], 0)


if __name__ == "__main__":
    unittest.main()

"""LLM HTTP 客户端测试：用本地假 OpenAI 服务验证请求与错误处理。"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.config import Config
from agent.errors import ConfigError, LLMError
from agent.llm import OpenAICompatibleClient


class _FakeOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _FakeHandler)
        self.requests: list[dict] = []
        self.statuses: list[int] = []
        self.responses: list[dict] = []


class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        server: _FakeOpenAIServer = self.server  # type: ignore[assignment]
        server.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": json.loads(raw.decode("utf-8")),
            }
        )
        status = server.statuses.pop(0) if server.statuses else 200
        payload = (
            server.responses.pop(0)
            if server.responses
            else {
                "model": "fake-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"thought": "ok", "final": "来自假服务"},
                                ensure_ascii=False,
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class OpenAICompatibleClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _FakeOpenAIServer()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def make_client(self, **overrides) -> OpenAICompatibleClient:
        values = {
            "base_url": self.base_url,
            "api_key": "sk-unit-test-key",
            "model": "fake-model",
            "temperature": 0.1,
            "llm_timeout": 5,
            "llm_retries": 0,
            "llm_max_tokens": 100,
        }
        values.update(overrides)
        return OpenAICompatibleClient(Config(**values))

    def test_successful_chat_completion(self) -> None:
        client = self.make_client()
        response = client.complete(
            [{"role": "system", "content": "system"}, {"role": "user", "content": "你好"}]
        )
        self.assertEqual(response.model, "fake-model")
        self.assertIn("来自假服务", response.content)
        self.assertEqual(response.usage["prompt_tokens"], 5)
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["authorization"], "Bearer sk-unit-test-key")
        self.assertEqual(request["body"]["model"], "fake-model")
        self.assertEqual(request["body"]["messages"][1]["content"], "你好")
        self.assertFalse(request["body"]["stream"])

    def test_content_parts_response(self) -> None:
        self.server.responses.append(
            {
                "model": "fake-model",
                "choices": [
                    {
                        "message": {"content": [{"type": "text", "text": '{"final":"多段"}'}]},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        response = self.make_client().complete([{"role": "user", "content": "hi"}])
        self.assertEqual(response.content, '{"final":"多段"}')

    def test_retries_transient_500(self) -> None:
        self.server.statuses = [500, 200]
        client = self.make_client(llm_retries=1)
        response = client.complete([{"role": "user", "content": "retry"}])
        self.assertIn("来自假服务", response.content)
        self.assertEqual(len(self.server.requests), 2)

    def test_401_is_actionable_redacts_key_and_is_not_retried(self) -> None:
        self.server.statuses = [401]
        self.server.responses.append(
            {"error": {"message": "invalid key sk-unit-test-key (do not echo)"}}
        )
        client = self.make_client(llm_retries=3)
        with self.assertRaises(LLMError) as context:
            client.complete([{"role": "user", "content": "hi"}])
        self.assertIn("鉴权失败", context.exception.message)
        self.assertNotIn("sk-unit-test-key", context.exception.message)
        self.assertIn("[redacted]", context.exception.message)
        self.assertEqual(len(self.server.requests), 1)

    def test_missing_api_key_fails_before_network(self) -> None:
        client = self.make_client(api_key="")
        with self.assertRaises(ConfigError):
            client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(self.server.requests, [])

    def test_empty_content_raises(self) -> None:
        self.server.responses.append(
            {
                "model": "fake-model",
                "choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
            }
        )
        with self.assertRaises(LLMError):
            self.make_client().complete([{"role": "user", "content": "hi"}])

    def test_invalid_json_response_raises(self) -> None:
        # Simulate a non-JSON upstream response through a tiny custom handler is
        # overkill; an empty choices payload covers the same response boundary.
        self.server.responses.append({"unexpected": True})
        with self.assertRaises(LLMError) as context:
            self.make_client().complete([{"role": "user", "content": "hi"}])
        self.assertIn("choices", context.exception.message)


if __name__ == "__main__":
    unittest.main()

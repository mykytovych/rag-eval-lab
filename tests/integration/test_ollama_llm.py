"""OllamaLLM against a stub HTTP server on 127.0.0.1: no Ollama, no network."""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

from rag_eval_lab.llm import (
    MAX_REPLY_TOKENS,
    NUM_CTX,
    LLMTimeoutError,
    OllamaLLM,
    Reply,
    UnfinishedReplyError,
)


class StubOllama(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict[str, Any]]] = []
    status = 200
    done_reason = "stop"
    delay = 0.0

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubOllama.requests.append({"path": self.path, "body": body})
        time.sleep(self.delay)
        reply = {
            "message": {"role": "assistant", "content": "Use Depends [1]."},
            "done_reason": self.done_reason,
            "prompt_eval_count": 12,
            "eval_count": 34,
        }
        payload = json.dumps(reply if self.status == 200 else {"error": "model not found"})
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    StubOllama.requests = []
    StubOllama.status = 200
    StubOllama.done_reason = "stop"
    StubOllama.delay = 0.0
    httpd = HTTPServer(("127.0.0.1", 0), StubOllama)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_complete_sends_one_deterministic_chat_request(server: str) -> None:
    llm = OllamaLLM("qwen-test", base_url=server)

    assert llm.complete("be brief", "how?") == Reply("Use Depends [1].", 12, 34)
    (request,) = StubOllama.requests
    assert request["path"] == "/api/chat"
    assert request["body"] == {
        "model": "qwen-test",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "how?"},
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 0,
            "num_ctx": NUM_CTX,
            "num_predict": MAX_REPLY_TOKENS,
        },
    }


def test_think_is_sent_only_when_set(server: str) -> None:
    OllamaLLM("m", base_url=server, think=False).complete("s", "u")
    OllamaLLM("m", base_url=server).complete("s", "u")
    first, second = (r["body"] for r in StubOllama.requests)
    assert first["think"] is False
    assert "think" not in second


def test_gpu_layers_are_sent_only_when_set(server: str) -> None:
    OllamaLLM("m", base_url=server, gpu_layers=37).complete("s", "u")
    OllamaLLM("m", base_url=server).complete("s", "u")
    first, second = (r["body"]["options"] for r in StubOllama.requests)
    assert first["num_gpu"] == 37
    assert "num_gpu" not in second


def test_context_and_reply_limit_can_be_set(server: str) -> None:
    OllamaLLM("m", base_url=server, num_ctx=8192, max_reply_tokens=6144).complete("s", "u")
    (request,) = StubOllama.requests
    assert request["body"]["options"]["num_ctx"] == 8192
    assert request["body"]["options"]["num_predict"] == 6144


def test_a_slow_reply_is_reported_as_a_timeout(server: str) -> None:
    StubOllama.delay = 0.5
    with pytest.raises(LLMTimeoutError, match="did not reply within"):
        OllamaLLM("m", base_url=server, timeout=0.1).complete("s", "u")


def test_a_reply_cut_at_the_limit_is_not_returned_as_an_answer(server: str) -> None:
    StubOllama.done_reason = "length"
    with pytest.raises(UnfinishedReplyError, match="did not finish") as caught:
        OllamaLLM("m", base_url=server).complete("s", "u")
    assert (caught.value.prompt_tokens, caught.value.completion_tokens) == (12, 34)


def test_an_error_status_is_reported_with_the_server_message(server: str) -> None:
    StubOllama.status = 404
    with pytest.raises(RuntimeError, match=r"404.*model not found"):
        OllamaLLM("missing", base_url=server).complete("s", "u")


def test_an_unreachable_server_says_so() -> None:
    llm = OllamaLLM("m", base_url="http://127.0.0.1:9", timeout=2)
    with pytest.raises(RuntimeError, match="cannot reach Ollama"):
        llm.complete("s", "u")


@pytest.mark.parametrize(
    "url", ["https://127.0.0.1:11434", "http://192.168.1.5:11434", "http://example.com"]
)
def test_only_a_local_http_url_is_accepted(url: str) -> None:
    with pytest.raises(ValueError, match=r"127\.0\.0\.1"):
        OllamaLLM("m", base_url=url)

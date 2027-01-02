import json
from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import FakeLLM
from fastapi.testclient import TestClient

from rag_eval_lab.api import create_app
from rag_eval_lab.cache import CachedLLM, SqliteCache
from rag_eval_lab.generation import REFUSAL
from rag_eval_lab.llm import LLMError, LLMTimeoutError, UnfinishedReplyError
from rag_eval_lab.models import Chunk, ScoredChunk


class TwoChunks:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        chunks = [
            Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=("first",), text="a"),
            Chunk(chunk_id="b.md:0", doc_id="b.md", anchors=(), text="b"),
        ]
        return [ScoredChunk(chunk=c, score=1.0) for c in chunks]


def client(tmp_path: Path, reply: Callable[[str, str], str]) -> TestClient:
    llm = CachedLLM(FakeLLM(reply), SqliteCache(tmp_path / "answers.sqlite"))
    app = create_app(TwoChunks(), llm, tmp_path / "ask.jsonl")
    return TestClient(app, base_url="http://localhost")


def test_an_answer_comes_with_its_sources_and_then_from_the_cache(tmp_path: Path) -> None:
    api = client(tmp_path, lambda system, user: "Use it [2][1].\n")

    first = api.post("/ask", json={"question": "How?"})
    second = api.post("/ask", json={"question": "How?"})

    assert first.status_code == 200
    body = first.json()
    assert body.pop("seconds") >= 0
    assert body == {
        "answer": "Use it [2][1].",
        "refused": False,
        "sources": [
            {"number": 2, "page": "b.md", "anchor": None},
            {"number": 1, "page": "a.md", "anchor": "first"},
        ],
        "cached": False,
    }
    assert second.json()["cached"] is True
    traces = (tmp_path / "ask.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["cached"] for line in traces] == [False, True]


def test_a_refusal_is_a_normal_response(tmp_path: Path) -> None:
    response = client(tmp_path, lambda system, user: REFUSAL).post("/ask", json={"question": "?"})
    assert response.status_code == 200
    assert (response.json()["refused"], response.json()["sources"]) == (True, [])


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (LLMError("cannot reach Ollama"), 503),
        (LLMTimeoutError("did not reply within 600 seconds"), 504),
        (UnfinishedReplyError("did not finish within 4096 tokens"), 504),
    ],
)
def test_model_failures_have_their_own_status(tmp_path: Path, error: LLMError, status: int) -> None:
    def reply(system: str, user: str) -> str:
        raise error

    response = client(tmp_path, reply).post("/ask", json={"question": "How?"})
    assert (response.status_code, response.json()) == (status, {"detail": str(error)})


@pytest.mark.parametrize("body", [{}, {"question": " "}, {"question": "x" * 501}])
def test_an_invalid_question_never_reaches_the_model(tmp_path: Path, body: dict[str, str]) -> None:
    def reply(system: str, user: str) -> str:
        raise AssertionError("the model was called")

    assert client(tmp_path, reply).post("/ask", json=body).status_code == 422


def test_a_foreign_host_name_is_refused(tmp_path: Path) -> None:
    api = client(tmp_path, lambda system, user: "Yes [1].")
    response = api.post("/ask", json={"question": "How?"}, headers={"Host": "evil.example"})
    assert response.status_code == 400

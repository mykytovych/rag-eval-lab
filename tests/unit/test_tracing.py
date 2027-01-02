import json
from pathlib import Path

import pytest
from fakes import FakeLLM

from rag_eval_lab.generation import SYSTEM_PROMPT, answer_question
from rag_eval_lab.llm import UnfinishedReplyError
from rag_eval_lab.models import Chunk, ScoredChunk
from rag_eval_lab.tracing import Trace, record_stages, stage

CHUNK = Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=(), text="Use Depends here.")


class OneChunk:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=CHUNK, score=0.5)]


def test_cost_by_hand() -> None:
    trace = Trace("q", "m", "s", prompt_tokens=2_000, completion_tokens=1_000)
    # 2000 * 0.0636 / 1e6 + 1000 * 0.265 / 1e6 = 0.0001272 + 0.000265
    assert trace.cost_usd == pytest.approx(0.0003922)
    trace.cached = True
    assert trace.cost_usd == 0


def test_stages_are_recorded_only_inside_the_block_and_also_on_failure() -> None:
    seconds: dict[str, float] = {}
    with pytest.raises(ValueError), record_stages(seconds), stage("outer"), stage("inner"):
        raise ValueError
    with stage("later"):
        pass
    assert seconds.keys() == {"outer", "inner"}
    assert seconds["outer"] >= seconds["inner"] >= 0


def test_a_request_appends_one_line(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "ask.jsonl"
    llm = FakeLLM(lambda system, user: "Use it [1].")

    answer_question("How?", OneChunk(), llm, trace_file=path)
    answer_question("Why?", OneChunk(), llm, trace_file=path)

    first, second = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert (first["question"], second["question"]) == ("How?", "Why?")
    assert first["chunks"] == [{"id": "a.md:0", "score": 0.5}]
    assert (first["system"], first["prompt"]) == llm.calls[0]
    assert first["system"] == SYSTEM_PROMPT
    assert (first["answer"], first["error"], first["cached"]) == ("Use it [1].", None, False)
    assert first["completion_tokens"] == 3
    assert first["cost_usd"] > 0
    assert first["seconds"].keys() == {"retrieve", "generate", "total"}


def test_an_unfinished_reply_is_traced_with_its_tokens(tmp_path: Path) -> None:
    def reply(system: str, user: str) -> str:
        raise UnfinishedReplyError("too long", prompt_tokens=10, completion_tokens=4096)

    path = tmp_path / "ask.jsonl"
    with pytest.raises(UnfinishedReplyError):
        answer_question("How?", OneChunk(), FakeLLM(reply), trace_file=path)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert (record["error"], record["completion_tokens"]) == ("too long", 4096)
    assert "generate" in record["seconds"]

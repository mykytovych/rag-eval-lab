from fakes import FakeLLM

from rag_eval_lab.eval.generation_eval import evaluate_generation
from rag_eval_lab.eval.golden import Fact, GoldenItem, Location
from rag_eval_lab.generation import REFUSAL
from rag_eval_lab.llm import UnfinishedReplyError
from rag_eval_lab.models import Chunk, ScoredChunk

CHUNK = Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=(), text="Use Depends here.")


class OneChunk:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=CHUNK, score=1.0)]


def test_every_question_is_answered_and_checked_in_order() -> None:
    items = [
        GoldenItem(
            id="q1",
            question="How?",
            evidence=(Fact(alternatives=(Location(doc_id="a.md", anchor="a", quote="Depends"),)),),
        ),
        GoldenItem(id="u1", question="HTTP/3?"),
    ]
    llm = FakeLLM(lambda system, user: REFUSAL if "HTTP/3" in user else "Use Depends [1].")

    results = evaluate_generation(OneChunk(), llm, items)

    assert [r.item.id for r in results] == ["q1", "u1"]
    assert results[0].checks.fact_coverage == 1.0
    assert results[1].checks.refused
    assert all(r.seconds >= 0 for r in results)


def test_an_unfinished_reply_is_a_failure_and_does_not_stop_the_run() -> None:
    def reply(system: str, user: str) -> str:
        if "slow" in user:
            raise UnfinishedReplyError("too long")
        return REFUSAL

    items = [GoldenItem(id="u1", question="slow?"), GoldenItem(id="u2", question="HTTP/3?")]

    results = evaluate_generation(OneChunk(), FakeLLM(reply), items)

    assert [r.checks.failed for r in results] == [True, False]
    assert not results[0].checks.refused

import pytest

from rag_eval_lab.eval.golden import Evidence, GoldenItem
from rag_eval_lab.eval.retrieval_eval import evaluate_retrieval
from rag_eval_lab.models import Chunk, ScoredChunk

CHUNKS = [
    Chunk(chunk_id="p.md:0", doc_id="p.md", anchors=("a",), text="alpha beta"),
    Chunk(chunk_id="p.md:1", doc_id="p.md", anchors=("a",), text="beta  gamma\ndelta"),
    Chunk(chunk_id="q.md:0", doc_id="q.md", anchors=("b",), text="gamma delta"),
]


class FixedRetriever:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        by_id = {c.chunk_id: c for c in CHUNKS}
        return [ScoredChunk(chunk=by_id[i], score=0.0) for i in ["q.md:0", "p.md:1"][:k]]


def test_relevance_comes_from_quotes_on_the_evidence_page() -> None:
    item = GoldenItem(
        id="q1",
        question="?",
        evidence=(
            # Contained in p.md:1 (whitespace-normalised); q.md:0 has the words but is another page.
            Evidence(doc_id="p.md", anchor="a", quote="gamma delta"),
            Evidence(doc_id="p.md", anchor="a", quote="not in any chunk"),
        ),
    )
    unanswerable = GoldenItem(id="q2", question="?")
    report = evaluate_retrieval(FixedRetriever(), [item, unanswerable], CHUNKS, k=2)

    (result,) = report.questions  # the unanswerable question is skipped
    assert result.recall == 0.5  # one of two quotes found
    assert result.reciprocal_rank == 0.5  # first relevant chunk at rank 2
    assert result.ndcg == pytest.approx(0.630930, abs=1e-6)  # 1/log2(3) over an ideal of 1
    assert result.unreachable == 1
    assert result.retrieved == ("q.md:0", "p.md:1")


def test_a_set_without_answerable_questions_is_an_error() -> None:
    with pytest.raises(ValueError, match="no answerable"):
        evaluate_retrieval(FixedRetriever(), [GoldenItem(id="q", question="?")], CHUNKS, k=2)

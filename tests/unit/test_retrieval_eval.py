import pytest

from rag_eval_lab.eval.golden import Fact, GoldenItem, Location
from rag_eval_lab.eval.retrieval_eval import evaluate_retrieval
from rag_eval_lab.models import Chunk, ScoredChunk

CHUNKS = [
    Chunk(chunk_id="p.md:0", doc_id="p.md", anchors=("a",), text="alpha beta"),
    Chunk(chunk_id="p.md:1", doc_id="p.md", anchors=("a",), text="beta  gamma\ndelta"),
    Chunk(chunk_id="q.md:0", doc_id="q.md", anchors=("b",), text="gamma delta"),
]


class FixedRetriever:
    def __init__(self) -> None:
        self.asked_for: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_for.append(k)
        by_id = {c.chunk_id: c for c in CHUNKS}
        return [ScoredChunk(chunk=by_id[i], score=0.0) for i in ["q.md:0", "p.md:1"][:k]]


def test_relevance_comes_from_quotes_on_the_evidence_page() -> None:
    item = GoldenItem(
        id="q1",
        question="?",
        evidence=(
            # Fact 1: contained in p.md:1 (whitespace-normalised); q.md:0 has the words too,
            # but it is another page. Fact 2: its only location is in no chunk.
            Fact(alternatives=(Location(doc_id="p.md", anchor="a", quote="gamma delta"),)),
            Fact(alternatives=(Location(doc_id="p.md", anchor="a", quote="not in any chunk"),)),
        ),
    )
    unanswerable = GoldenItem(id="q2", question="?")
    retriever = FixedRetriever()
    report = evaluate_retrieval(retriever, [item, unanswerable], CHUNKS)

    (result,) = report.questions  # the unanswerable question is skipped
    assert retriever.asked_for == [10]  # one retrieval of the deepest cutoff
    assert result.metrics["recall@5"] == result.metrics["recall@10"] == 0.5  # 1 of 2 facts
    assert result.metrics["mrr@10"] == 0.5  # first relevant chunk at rank 2
    # DCG = 1/log2(3) = 0.630930; IDCG = 1 + 0.630930 (two facts); nDCG = 0.386852
    assert result.metrics["ndcg@10"] == pytest.approx(0.386852, abs=1e-6)
    assert result.unreachable == 1
    assert result.retrieved == ("q.md:0", "p.md:1")
    assert report.values("mrr@10") == [0.5]
    assert report.mean("recall@10") == 0.5


def test_any_alternative_location_satisfies_a_fact() -> None:
    fact = Fact(
        alternatives=(
            Location(doc_id="p.md", anchor="a", quote="alpha beta"),  # in p.md:0, not retrieved
            Location(doc_id="q.md", anchor="b", quote="gamma delta"),  # in q.md:0, rank 1
        )
    )
    report = evaluate_retrieval(
        FixedRetriever(), [GoldenItem(id="q1", question="?", evidence=(fact,))], CHUNKS
    )
    (result,) = report.questions
    assert set(result.metrics.values()) == {1.0}


def test_a_set_without_answerable_questions_is_an_error() -> None:
    with pytest.raises(ValueError, match="no answerable"):
        evaluate_retrieval(FixedRetriever(), [GoldenItem(id="q", question="?")], CHUNKS)

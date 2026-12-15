from collections.abc import Sequence

import numpy as np
import pytest

from rag_eval_lab.embeddings import Vectors
from rag_eval_lab.models import Chunk, ScoredChunk
from rag_eval_lab.retrieval.bm25 import BM25Retriever, tokenize
from rag_eval_lab.retrieval.dense import DenseRetriever
from rag_eval_lab.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


def chunk(chunk_id: str, text: str = "") -> Chunk:
    return Chunk(chunk_id=chunk_id, doc_id="page.md", anchors=(), text=text)


def ids(results: list[ScoredChunk]) -> list[str]:
    return [scored.chunk.chunk_id for scored in results]


# Three documents: lengths 2, 3, 1; N = 3, average length = 2; k1 = 1.2, b = 0.75.
CORPUS = [chunk("d0", "a b"), chunk("d1", "A c c"), chunk("d2", "d")]


def test_tokenize_lowercases_and_keeps_identifiers() -> None:
    assert tokenize("Use response_model, not Response!") == [
        "use",
        "response_model",
        "not",
        "response",
    ]


def test_bm25_scores_match_hand_computation() -> None:
    # idf(a) = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6) = 0.470004
    # idf(c) = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(2.666667) = 0.980829
    # norm(d0) = 1.2 * (0.25 + 0.75 * 2/2) = 1.2;  norm(d1) = 1.2 * (0.25 + 0.75 * 3/2) = 1.65
    # d0, "a": tf 1 -> 0.470004 * 1 * 2.2 / (1 + 1.2) = 0.470004
    # d1, "a": tf 1 -> 0.470004 * 2.2 / (1 + 1.65) = 0.390192
    # d1, "c": tf 2 -> 0.980829 * 2 * 2.2 / (2 + 1.65) = 1.182369
    scores = BM25Retriever(CORPUS).scores("a c")
    np.testing.assert_allclose(scores, [0.470004, 0.390192 + 1.182369, 0.0], atol=1e-6)


def test_bm25_counts_a_repeated_query_term_once() -> None:
    retriever = BM25Retriever(CORPUS)
    np.testing.assert_array_equal(retriever.scores("c c c"), retriever.scores("c"))


def test_bm25_returns_only_matching_chunks_best_first() -> None:
    assert ids(BM25Retriever(CORPUS).retrieve("a", k=3)) == ["d0", "d1"]
    assert BM25Retriever(CORPUS).retrieve("unknown", k=3) == []


def test_rrf_with_small_constant_matches_hand_computation() -> None:
    # k=1: a = 1/2; b = 1/3 + 1/2 = 5/6; c = 1/4 + 1/3 = 7/12; d = 1/4
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=1)
    assert [item for item, _ in fused] == ["b", "c", "a", "d"]
    assert [score for _, score in fused] == pytest.approx([5 / 6, 7 / 12, 1 / 2, 1 / 4])


def test_rrf_breaks_ties_by_id() -> None:
    # "x" and "y" are both ranked first once: equal scores, so alphabetical order decides.
    assert [item for item, _ in reciprocal_rank_fusion([["y"], ["x"]])] == ["x", "y"]


class StubRetriever:
    def __init__(self, ranking: list[str]) -> None:
        self._ranking = ranking

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=chunk(i), score=0.0) for i in self._ranking[:k]]


def test_hybrid_fuses_rankings_and_cuts_to_k() -> None:
    hybrid = HybridRetriever([StubRetriever(["a", "b", "c"]), StubRetriever(["b", "c", "d"])])
    assert ids(hybrid.retrieve("q", k=2)) == ["b", "c"]


class StubEmbedder:
    model_id = "stub"
    max_tokens = 10

    def __init__(self) -> None:
        self.queries: list[str] = []

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return []

    def embed(self, texts: Sequence[str]) -> Vectors:
        self.queries.extend(texts)
        return np.array([[1.0, 0.0]], dtype=np.float32)


def test_dense_ranks_by_dot_product_and_prefixes_the_query() -> None:
    vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    embedder = StubEmbedder()
    retriever = DenseRetriever(
        [chunk("x"), chunk("y"), chunk("z")], vectors, embedder, query_instruction="Q: "
    )
    results = retriever.retrieve("hello", k=2)
    assert ids(results) == ["y", "z"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.6])
    assert embedder.queries == ["Q: hello"]

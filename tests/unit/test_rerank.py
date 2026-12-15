from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from rag_eval_lab.models import Chunk, ScoredChunk
from rag_eval_lab.retrieval.rerank import RerankingRetriever


class ListRetriever:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids
        self.asked_for: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_for.append(k)
        return [
            ScoredChunk(chunk=Chunk(chunk_id=i, doc_id="p.md", anchors=(), text=i), score=0.0)
            for i in self._ids[:k]
        ]


class LengthReranker:
    """Scores a passage by its length, so the expected order is easy to see."""

    def score(self, query: str, passages: Sequence[str]) -> NDArray[np.float32]:
        return np.array([len(p) for p in passages], dtype=np.float32)


def test_reranker_reorders_the_base_candidates_and_cuts_to_k() -> None:
    base = ListRetriever(["a", "ccc", "bb", "dddd"])
    results = RerankingRetriever(base, LengthReranker(), depth=3).retrieve("q", k=2)
    assert [r.chunk.chunk_id for r in results] == ["ccc", "bb"]  # "dddd" is beyond depth 3
    assert [r.score for r in results] == [3.0, 2.0]
    assert base.asked_for == [3]


def test_reranker_returns_nothing_without_candidates() -> None:
    assert RerankingRetriever(ListRetriever([]), LengthReranker()).retrieve("q", k=5) == []

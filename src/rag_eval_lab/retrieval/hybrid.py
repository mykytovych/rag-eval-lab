"""Hybrid retrieval with Reciprocal Rank Fusion (ADR-009)."""

from collections import defaultdict
from collections.abc import Sequence

from rag_eval_lab.models import Chunk, ScoredChunk
from rag_eval_lab.retrieval import Retriever

RRF_K = 60
CANDIDATES = 50  # results taken from each retriever before fusion


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum of 1 / (k + rank). Ties are broken by id."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridRetriever:
    def __init__(self, retrievers: Sequence[Retriever], candidates: int = CANDIDATES) -> None:
        self._retrievers = list(retrievers)
        self._candidates = candidates

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        results = [r.retrieve(query, self._candidates) for r in self._retrievers]
        chunks: dict[str, Chunk] = {
            scored.chunk.chunk_id: scored.chunk for result in results for scored in result
        }
        rankings = [[scored.chunk.chunk_id for scored in result] for result in results]
        fused = reciprocal_rank_fusion(rankings)[:k]
        return [ScoredChunk(chunk=chunks[chunk_id], score=score) for chunk_id, score in fused]

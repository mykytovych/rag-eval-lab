"""Exact nearest-neighbour search over normalised embeddings (ADR-006)."""

from collections.abc import Sequence

import numpy as np

from rag_eval_lab.embeddings import Embedder, Vectors
from rag_eval_lab.models import Chunk, ScoredChunk

# Recommended by the bge-small-en-v1.5 model card for short queries that retrieve passages.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Vectors,
        embedder: Embedder,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder
        self._query_instruction = query_instruction

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        query_vector = self._embedder.embed([self._query_instruction + query])[0]
        scores = self._vectors @ query_vector  # cosine similarity: all vectors are unit length
        top = np.argsort(-scores, kind="stable")[:k]
        return [ScoredChunk(chunk=self._chunks[i], score=float(scores[i])) for i in top]

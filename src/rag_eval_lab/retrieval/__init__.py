"""Retrievers: BM25, dense and hybrid, all behind one interface."""

from typing import Protocol

from rag_eval_lab.models import ScoredChunk


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """Return at most `k` chunks, best first."""
        ...

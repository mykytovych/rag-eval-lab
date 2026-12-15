"""Construct a retriever by name from a loaded index."""

from enum import StrEnum

from rag_eval_lab.embeddings import Embedder
from rag_eval_lab.index import Index
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.retrieval.bm25 import BM25Retriever
from rag_eval_lab.retrieval.dense import DenseRetriever
from rag_eval_lab.retrieval.hybrid import HybridRetriever


class RetrieverName(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


def build_retriever(
    name: RetrieverName, index: Index, embedder: Embedder | None, query_instruction: str
) -> Retriever:
    bm25 = BM25Retriever(index.chunks)
    if name is RetrieverName.BM25:
        return bm25
    if embedder is None:
        raise ValueError(f"the {name} retriever needs an embedder")
    if embedder.model_id != index.manifest.model_id:
        raise ValueError(
            f"index was built with {index.manifest.model_id}, queries would use {embedder.model_id}"
        )
    dense = DenseRetriever(index.chunks, index.vectors, embedder, query_instruction)
    if name is RetrieverName.DENSE:
        return dense
    return HybridRetriever([bm25, dense])

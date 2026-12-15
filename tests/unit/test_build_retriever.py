import numpy as np
import pytest
from fakes import FakeEmbedder

from rag_eval_lab.index import Index, Manifest
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval.bm25 import BM25Retriever
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.hybrid import HybridRetriever

INDEX = Index(
    manifest=Manifest(
        corpus_commit="test",
        model_id="fake",
        chunking=ChunkingConfig(strategy=Strategy.HEADING, max_tokens=10),
        documents={},
    ),
    chunks=[Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=(), text="alpha")],
    vectors=np.ones((1, 8), dtype=np.float32),
)


def test_bm25_needs_no_embedder() -> None:
    assert isinstance(build_retriever(RetrieverName.BM25, INDEX, None, ""), BM25Retriever)


def test_hybrid_is_built_with_a_matching_embedder() -> None:
    retriever = build_retriever(RetrieverName.HYBRID, INDEX, FakeEmbedder(), "")
    assert isinstance(retriever, HybridRetriever)


def test_dense_refuses_an_embedder_other_than_the_index_model() -> None:
    with pytest.raises(ValueError, match="built with fake"):
        build_retriever(RetrieverName.DENSE, INDEX, FakeEmbedder("other"), "")

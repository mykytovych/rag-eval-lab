"""Cross-encoder reranking of first-stage candidates (ADR-012)."""

from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

from rag_eval_lab.hub import ensure_files
from rag_eval_lab.models import ScoredChunk
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.tracing import stage

RERANKER_REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
# model.onnx matches the Hub's LFS object id; tokenizer.json was checked against its git blob id
# (it is the same file as the embedder's: both use the bert-base-uncased vocabulary).
RERANKER_FILES = {
    "onnx/model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
MAX_PAIR_TOKENS = 512
RERANK_DEPTH = 30


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> NDArray[np.float32]:
        """Relevance of each passage to the query; higher is more relevant."""
        ...


def ensure_reranker(model_dir: Path) -> Path:
    return ensure_files(RERANKER_REPO, RERANKER_REVISION, RERANKER_FILES, model_dir)


class CrossEncoderReranker:
    def __init__(self, model_dir: Path, batch_size: int = 16) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.no_padding()
        # Over-long pairs keep the whole query and lose the end of the passage.
        self._tokenizer.enable_truncation(MAX_PAIR_TOKENS, strategy="only_second")
        self._session = ort.InferenceSession(
            str(model_dir / "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> NDArray[np.float32]:
        scores = [
            self._score_batch(query, list(batch)) for batch in batched(passages, self._batch_size)
        ]
        return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)

    def _score_batch(self, query: str, passages: list[str]) -> NDArray[np.float32]:
        encodings = self._tokenizer.encode_batch([(query, p) for p in passages])
        longest = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(passages), longest), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for row, encoding in enumerate(encodings):
            n = len(encoding.ids)
            ids[row, :n] = encoding.ids
            mask[row, :n] = 1
            types[row, :n] = encoding.type_ids
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        logits = self._session.run(None, {k: v for k, v in feeds.items() if k in self._inputs})
        return np.asarray(logits[0], dtype=np.float32)[:, 0]


class RerankingRetriever:
    """Take the base retriever's top `depth` candidates and reorder them with a reranker."""

    def __init__(self, base: Retriever, reranker: Reranker, depth: int = RERANK_DEPTH) -> None:
        self._base = base
        self._reranker = reranker
        self._depth = depth

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        candidates = self._base.retrieve(query, self._depth)
        if not candidates:
            return []
        with stage("rerank"):
            scores = self._reranker.score(query, [c.chunk.text for c in candidates])
        order = np.argsort(-scores, kind="stable")[:k]
        return [ScoredChunk(chunk=candidates[i].chunk, score=float(scores[i])) for i in order]

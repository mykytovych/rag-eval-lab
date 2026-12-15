"""Local text embeddings with BAAI/bge-small-en-v1.5 on ONNX Runtime (ADR-005)."""

import hashlib
from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from tokenizers import Tokenizer

MODEL_REPO = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# SHA-256 of each file at MODEL_REVISION; model.onnx matches the Hub's LFS object id and
# tokenizer.json was checked against the Hub's git blob id.
MODEL_FILES = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
MODEL_LIMIT = 512  # tokens, including [CLS] and [SEP]

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    model_id: str
    max_tokens: int  # longest text, in tokens without special tokens, that is embedded whole

    def token_spans(self, text: str) -> list[tuple[int, int]]: ...

    def embed(self, texts: Sequence[str]) -> Vectors: ...


def ensure_model(model_dir: Path) -> Path:
    """Download the pinned model files if missing and verify their SHA-256."""
    for name, expected in MODEL_FILES.items():
        path = model_dir / name
        if not path.exists():
            hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=model_dir)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{path} has SHA-256 {actual}, expected {expected}")
    return model_dir


class OnnxEmbedder:
    """CLS-pooled, L2-normalised sentence embeddings, as in the model's reference usage."""

    model_id = f"{MODEL_REPO}@{MODEL_REVISION}"
    max_tokens = MODEL_LIMIT - 2

    def __init__(self, model_dir: Path, batch_size: int = 32) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        # The file ships with truncation settings; turn them off so token counts are honest.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._session = ort.InferenceSession(
            str(model_dir / "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._batch_size = batch_size

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).offsets)

    def embed(self, texts: Sequence[str]) -> Vectors:
        parts = [self._embed_batch(list(batch)) for batch in batched(texts, self._batch_size)]
        if not parts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(parts)

    def _embed_batch(self, texts: list[str]) -> Vectors:
        encodings = self._tokenizer.encode_batch(texts)
        longest = max(len(e.ids) for e in encodings)
        if longest > MODEL_LIMIT:
            raise ValueError(f"a text has {longest} tokens; the model accepts {MODEL_LIMIT}")

        ids = np.zeros((len(texts), longest), dtype=np.int64)
        mask = np.zeros((len(texts), longest), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            ids[row, : len(encoding.ids)] = encoding.ids
            mask[row, : len(encoding.ids)] = 1
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}

        hidden = self._session.run(None, {k: v for k, v in feeds.items() if k in self._inputs})[0]
        cls = np.asarray(hidden, dtype=np.float32)[:, 0, :]
        return (cls / np.linalg.norm(cls, axis=1, keepdims=True)).astype(np.float32)

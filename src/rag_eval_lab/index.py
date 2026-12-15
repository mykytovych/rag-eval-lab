"""File-based vector index: chunks, their embeddings and what they were built from (ADR-006)."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from rag_eval_lab.embeddings import Vectors
from rag_eval_lab.ingest.chunking import ChunkingConfig
from rag_eval_lab.models import Chunk

MANIFEST = "manifest.json"
CHUNKS = "chunks.jsonl"
VECTORS = "embeddings.npy"


class Manifest(BaseModel):
    corpus_commit: str
    model_id: str
    chunking: ChunkingConfig
    documents: dict[str, str]  # doc_id -> SHA-256 of the cleaned page text


@dataclass(frozen=True)
class Index:
    manifest: Manifest
    chunks: list[Chunk]
    vectors: Vectors  # row i is the embedding of chunks[i]


def save_index(index: Index, directory: Path) -> None:
    """Write to a temporary directory first so a crash never leaves a half-written index."""
    tmp = directory.with_name(directory.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / MANIFEST).write_text(index.manifest.model_dump_json(indent=2), encoding="utf-8")
    with (tmp / CHUNKS).open("w", encoding="utf-8") as file:
        file.writelines(chunk.model_dump_json() + "\n" for chunk in index.chunks)
    np.save(tmp / VECTORS, index.vectors, allow_pickle=False)
    if directory.exists():
        shutil.rmtree(directory)
    tmp.rename(directory)


def load_index(directory: Path) -> Index | None:
    if not (directory / MANIFEST).exists():
        return None
    manifest = Manifest.model_validate_json((directory / MANIFEST).read_text(encoding="utf-8"))
    with (directory / CHUNKS).open(encoding="utf-8") as file:
        chunks = [Chunk.model_validate_json(line) for line in file]
    vectors = np.load(directory / VECTORS, allow_pickle=False)
    if len(vectors) != len(chunks):
        raise ValueError(f"{directory}: {len(chunks)} chunks but {len(vectors)} vectors")
    return Index(manifest, chunks, vectors)

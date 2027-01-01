"""Build or update an index from the corpus, re-embedding only pages whose content changed."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag_eval_lab.cache import SqliteCache, embed_cached
from rag_eval_lab.embeddings import Embedder
from rag_eval_lab.index import Index, Manifest, load_index, save_index
from rag_eval_lab.ingest.chunking import ChunkingConfig, chunk_page
from rag_eval_lab.ingest.corpus import COMMIT, load_clean_pages
from rag_eval_lab.models import Chunk


@dataclass(frozen=True)
class IngestStats:
    documents: int
    unchanged: int  # pages whose chunks and vectors were reused
    removed: int  # pages that were in the previous index but are gone now
    chunks: int
    embedded_chunks: int
    cached_chunks: int  # vectors taken from the embedding cache
    written: bool  # False when the index was already up to date


def ingest(
    corpus_root: Path,
    index_dir: Path,
    config: ChunkingConfig,
    embedder: Embedder,
    cache: SqliteCache,
    corpus_commit: str = COMMIT,
) -> IngestStats:
    if config.max_tokens > embedder.max_tokens:
        raise ValueError(f"max_tokens {config.max_tokens} exceeds embedder limit")

    pages = load_clean_pages(corpus_root)
    hashes = {doc_id: hashlib.sha256(text.encode()).hexdigest() for doc_id, text in pages.items()}

    previous = load_index(index_dir)
    if previous and (
        previous.manifest.model_id != embedder.model_id or previous.manifest.chunking != config
    ):
        previous = None  # built with other settings: nothing can be reused
    old_hashes = previous.manifest.documents if previous else {}
    removed = len(old_hashes.keys() - hashes.keys())

    if previous and old_hashes == hashes:
        return IngestStats(len(pages), len(pages), 0, len(previous.chunks), 0, 0, written=False)

    old_rows: dict[str, list[int]] = defaultdict(list)
    for row, chunk in enumerate(previous.chunks if previous else []):
        old_rows[chunk.doc_id].append(row)

    chunks: list[Chunk] = []
    reused: list[tuple[int, int]] = []  # (position in chunks, row in the previous index)
    fresh: list[int] = []  # positions in chunks that need a new embedding
    unchanged = 0
    for doc_id, text in pages.items():
        if previous and old_hashes.get(doc_id) == hashes[doc_id]:
            unchanged += 1
            for row in old_rows[doc_id]:
                reused.append((len(chunks), row))
                chunks.append(previous.chunks[row])
            continue
        for n, draft in enumerate(chunk_page(text, config, embedder.token_spans)):
            fresh.append(len(chunks))
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{n}", doc_id=doc_id, anchors=draft.anchors, text=draft.text
                )
            )

    from_cache = 0
    dim = previous.vectors.shape[1] if previous else 0
    if fresh:
        new_vectors, from_cache = embed_cached(embedder, [chunks[i].text for i in fresh], cache)
        dim = new_vectors.shape[1]
    vectors = np.zeros((len(chunks), dim), dtype=np.float32)
    if previous:
        for position, row in reused:
            vectors[position] = previous.vectors[row]
    if fresh:
        vectors[fresh] = new_vectors

    manifest = Manifest(
        corpus_commit=corpus_commit, model_id=embedder.model_id, chunking=config, documents=hashes
    )
    save_index(Index(manifest, chunks, vectors), index_dir)
    return IngestStats(
        documents=len(pages),
        unchanged=unchanged,
        removed=removed,
        chunks=len(chunks),
        embedded_chunks=len(fresh) - from_cache,
        cached_chunks=from_cache,
        written=True,
    )

"""Content-addressed caches in SQLite: model replies (ADR-023) and embeddings (ADR-024)."""

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from rag_eval_lab.embeddings import Embedder, Vectors
from rag_eval_lab.llm import LLM, Reply


def content_key(*parts: object) -> str:
    """SHA-256 of the parts; JSON keeps ("ab", "c") and ("a", "bc") apart."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class SqliteCache:
    """Bytes by key in one file. Every call opens its own connection, so threads can share it."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value BLOB)")

    def get(self, keys: Sequence[str]) -> dict[str, bytes]:
        """The values of the keys that are present."""
        found = {}
        with closing(sqlite3.connect(self._path)) as db:
            for key in keys:
                row = db.execute("SELECT value FROM entries WHERE key = ?", (key,)).fetchone()
                if row is not None:
                    found[key] = row[0]
        return found

    def put(self, entries: Mapping[str, bytes]) -> None:
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executemany("INSERT OR REPLACE INTO entries VALUES (?, ?)", entries.items())


class CachedLLM:
    """Replies to a request that was answered before without calling the model."""

    def __init__(self, llm: LLM, cache: SqliteCache) -> None:
        self.model_id = llm.model_id
        self.settings = llm.settings
        self._llm = llm
        self._cache = cache

    def complete(self, system: str, user: str) -> Reply:
        key = content_key(self.model_id, self.settings, system, user)
        found = self._cache.get([key])
        if key in found:
            return Reply(**json.loads(found[key]), cached=True)
        reply = self._llm.complete(system, user)
        value = {
            "text": reply.text,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
        }
        self._cache.put({key: json.dumps(value).encode()})
        return reply


def embed_cached(
    embedder: Embedder, texts: Sequence[str], cache: SqliteCache
) -> tuple[Vectors, int]:
    """The vectors of `texts` and how many of them the embedder did not have to compute."""
    keys = [content_key(embedder.model_id, text) for text in texts]
    vectors = {k: np.frombuffer(v, dtype=np.float32) for k, v in cache.get(keys).items()}
    missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in vectors}
    if missing:
        computed = embedder.embed(list(missing.values()))
        cache.put({key: row.tobytes() for key, row in zip(missing, computed, strict=True)})
        vectors.update(zip(missing, computed, strict=True))
    return np.stack([vectors[key] for key in keys]), len(texts) - len(missing)

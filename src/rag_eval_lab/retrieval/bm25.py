"""Okapi BM25 with Lucene defaults (ADR-008)."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from rag_eval_lab.models import Chunk, ScoredChunk

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self._chunks = list(chunks)
        counts = [Counter(tokenize(chunk.text)) for chunk in self._chunks]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        average = lengths.mean() if len(lengths) else 0.0
        # The part of the denominator that depends only on the chunk: k1 * (1 - b + b * |d| / avg).
        self._norm = k1 * (1 - b + b * lengths / average) if average else lengths
        self._k1 = k1

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row, counter in enumerate(counts):
            for term, tf in counter.items():
                postings[term].append((row, tf))
        n = len(self._chunks)
        self._postings = {
            term: (np.array([r for r, _ in rows]), np.array([tf for _, tf in rows], np.float64))
            for term, rows in postings.items()
        }
        self._idf = {
            term: math.log(1 + (n - len(rows) + 0.5) / (len(rows) + 0.5))
            for term, rows in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk; repeated query terms count once."""
        scores = np.zeros(len(self._chunks))
        for term in set(tokenize(query)):
            if term not in self._postings:
                continue
            rows, tf = self._postings[term]
            scores[rows] += self._idf[term] * tf * (self._k1 + 1) / (tf + self._norm[rows])
        return scores

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        scores = self.scores(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [
            ScoredChunk(chunk=self._chunks[i], score=float(scores[i])) for i in top if scores[i] > 0
        ]

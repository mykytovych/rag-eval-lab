"""Retrieval metrics for one question (ADR-007). `ranked` holds chunk ids, best first."""

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], evidence: Sequence[set[str]], k: int) -> float:
    """Share of evidence items with at least one containing chunk in the top k.

    `evidence[i]` is the set of chunk ids that contain evidence quote i.
    """
    if not evidence:
        raise ValueError("recall is undefined for a question without evidence")
    top = set(ranked[:k])
    return sum(1 for chunks in evidence if chunks & top) / len(evidence)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant chunk in the top k, or 0 if there is none."""
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked[:k], start=1)
        if chunk_id in relevant
    )
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0

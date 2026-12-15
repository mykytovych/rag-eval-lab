"""Retrieval metrics for one question (ADR-007).

`ranked` holds chunk ids, best first. `evidence[i]` is the set of chunk ids that state fact i:
every chunk that contains a quote from any of the fact's alternative locations.
"""

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], evidence: Sequence[set[str]], k: int) -> float:
    """Share of facts stated by at least one chunk in the top k."""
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


def ndcg_at_k(ranked: Sequence[str], evidence: Sequence[set[str]], k: int) -> float:
    """nDCG where a rank gains 1 if its chunk states a fact that no higher chunk stated.

    Repeating a fact (overlapping windows, alternative locations) earns nothing, so a question
    with one fact scores 1 / log2(rank + 1) of the first chunk that states it. The ideal ranking
    states one new fact per rank.
    """
    covered: set[int] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        new = {i for i, chunks in enumerate(evidence) if i not in covered and chunk_id in chunks}
        if new:
            dcg += 1 / math.log2(rank + 1)
            covered |= new
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(evidence), k) + 1))
    return dcg / ideal if ideal else 0.0

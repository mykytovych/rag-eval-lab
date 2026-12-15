# ADR-009: Fusion method for hybrid retrieval

- Status: accepted
- Date: 2026-12-15

## Context

The hybrid retriever combines the BM25 and dense rankings. Their scores live on different
scales: BM25 is unbounded and depends on the query length, cosine similarity lies in [-1, 1].

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Reciprocal Rank Fusion: `score(d) = sum over rankings of 1 / (60 + rank(d))` | Uses ranks only, so score scales do not matter; no tuning; standard since Cormack et al. (2009) | Ignores how far apart the scores are |
| b. Weighted sum of min-max normalised scores with weight alpha | Uses score magnitudes | alpha must be tuned, which on 15 to 60 questions almost certainly overfits the golden set; min-max is sensitive to outliers |

## Decision

Option a with the conventional constant 60. Each retriever contributes its top 50 candidates;
the fused list is cut to k. Ties are broken by chunk id so results are deterministic.

## Consequences

- No hyperparameter is fitted to the golden set.
- A chunk ranked first by one retriever and absent from the other can lose to a chunk ranked
  moderately by both. That is RRF's intended behaviour and is visible in per-question results.

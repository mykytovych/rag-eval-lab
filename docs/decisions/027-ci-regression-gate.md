# ADR-027: CI regression gate

- Status: accepted
- Date: 2027-01-02

## Context

A change must not make the system worse unnoticed. CI runners have no GPU, so answers cannot be
checked there, and the LLM judge is not reliable enough to decide anything (ADR-020). Retrieval
metrics are deterministic: the same code and data give the same numbers.

## Options: what to check

| Option | nDCG@10 | Time on the laptop |
|---|---|---|
| a. Hybrid search with the reranker, the configuration of `ask` | 0.760 | 95 s |
| b. Hybrid search only | 0.736 | 4 s |

## Options: when to fail

| Option | Pros | Cons |
|---|---|---|
| a. A drop of more than 0.02 below a stored baseline | About one lost question of 52; catches real regressions | The baseline is updated after a deliberate change |
| b. The lower end of the interval (nDCG 0.67) | Almost never in the way | Misses a noticeable regression |
| c. Any change | Strictest | Small numeric differences between platforms would fail it |

## Decision

Option a for both: golden v1, `heading-384` with hybrid search and the reranker, nDCG@10 and
recall@10, at most 0.02 below `experiments/baseline.yaml`.

## Consequences

- The sampling error of the metrics does not matter here: the questions are fixed, so a drop comes
  from the change itself. Whether a small drop matters to users is a different question.
- The gate says nothing about the quality of the answers. That is still checked by hand.
- It runs as a separate CI job next to the tests. Models and embeddings are kept in the CI cache.
- The golden set is now also a regression test. Tuning until the gate passes would overfit to it,
  so tuning stays on the dev set.

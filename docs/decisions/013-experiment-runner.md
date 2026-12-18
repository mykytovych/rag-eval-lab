# ADR-013: Experiment runner

- Status: accepted
- Date: 2026-12-15

## Context

Retrieval configurations differ in chunking, retriever and reranking. Comparing them by hand is
slow and error-prone; results must be reproducible and traceable to the code, data and labels
that produced them.

## Options (configuration format)

| Option | Pros | Cons |
|---|---|---|
| a. Explicit list of named runs | Every run is visible | Verbose; easy to miss a combination |
| b. Grid of axes and values, expanded as a cartesian product | Compact; covers every combination | Combinatorial growth; axes must stay small |

## Decision

Option b. An experiment is a YAML file with a name, a golden set, a baseline run and a grid of
`chunking`, `retriever` and `reranker`. Missing indexes are built first (ingest is incremental,
so existing ones cost nothing).

`k` is not an axis: for retrieval it is a parameter of the metric, not of the system, so every
run reports recall@5, recall@10, MRR@10 and nDCG@10 from one retrieval of the top 10. It becomes
a system parameter in stage 4, where it sets how many chunks the LLM receives.

Each run writes `results/<experiment>/<run>.json` with the configuration, git commit (and whether
the tree was dirty), golden version and SHA-256, metrics with confidence intervals (ADR-011) and
per-question results. `results/<experiment>/comparison.md` holds the table with differences to
the baseline. Results are committed so the README can cite them.

Each run also reports nDCG@10 per question `kind` (ADR-010) with its interval, and
`comparison.md` adds a second table for it. Added after the first test run: the overall means
hid that every system is near 0.9 on lexical questions and much lower on paraphrased and
multi-fact ones, which is where the systems actually differ. Questions without a kind (the dev
set) are left out, so the table appears only for golden sets that have kinds.

## Consequences

- A result file is enough to tell what produced it.
- The stage-3 grid is 5 chunkings x 3 retrievers x 2 = 30 runs: heading 256, 384 and 510 tokens
  (510 is the embedder's limit, so "512" is not possible) and fixed 256/32 and 510/64.
- Index building dominates the first run of an experiment (a few minutes per chunking).
- Per-kind intervals are wide: the smallest group, multi-fact, has 9 questions in golden v1.

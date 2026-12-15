# ADR-006: Vector store

- Status: accepted
- Date: 2026-12-15

## Context

The corpus yields roughly one to two thousand chunks of 384-dimensional vectors. Retrieval
metrics are the core of the project, so the index should not add noise of its own. The brief
listed pgvector, Qdrant and FAISS as candidates.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. NumPy exact search (matrix product; `embeddings.npy` + `chunks.jsonl`) | No new dependency; milliseconds at this size; exact, so retrieval metrics carry no approximate-search error | No filtering or concurrent writes; does not scale to millions of vectors |
| b. FAISS | Fast; offers HNSW | At this size the same as NumPy plus a C++ dependency; metadata stored separately |
| c. Qdrant | Production story: payloads, filters, HNSW; local mode for tests | Another service and about seven client dependencies; unnecessary for about two thousand vectors |
| d. pgvector | SQL and metadata together | Postgres needed even for tests; heaviest to operate |

## Decision

Option a, deliberately deviating from the three candidates in the brief. The index is stored
as files; search is a dot product of normalized vectors. Retrieval code depends on a small
interface so a database can replace it.

## Consequences

- Exact nearest neighbours; measured latency is reported in the README.
- When the corpus grows by orders of magnitude (around 100k vectors and more) or needs metadata
  filters, Qdrant is the intended replacement.

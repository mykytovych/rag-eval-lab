# ADR-024: Embedding cache

- Status: accepted
- Date: 2027-01-02

## Context

An index is rebuilt for every chunking configuration. Of the 6193 chunks in the five indexes of
stage 3, 4420 have distinct texts: 29% of the embedding work repeats. Building one index takes
about two minutes on the CPU. Embedding a question takes 9 ms of a request of about a minute.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Cache the embeddings of documentation chunks | Saves the repeated work between configurations | Helps only when indexes are built |
| b. Cache questions too | Complete | Saves 9 ms per request |
| c. No cache | Simplest | Repeated work stays |

## Decision

Option a. The key is a hash of the embedding model (with its revision) and the chunk text; the
value is the vector, in `data/cache/embeddings.sqlite`.

## Consequences

- `ingest` reports how many vectors came from the cache.
- This is separate from the reuse of unchanged pages in `ingest`, which works only within one
  configuration.
- Another embedding model or revision never reads old vectors.

## Measured 2027-01-02

| Index | Embedded | From the cache | Time |
|---|---|---|---|
| `heading-384`, empty cache | 1372 | 0 | 157 s |
| `heading-510` after it | 286 | 945 (77%) | 49 s |
| `heading-384` again, in a new folder | 0 | 1372 | 3.6 s |

The vectors from the cache are identical to those of the existing index. The cache file takes
3.6 MB for these two configurations.

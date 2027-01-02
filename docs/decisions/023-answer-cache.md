# ADR-023: Answer cache

- Status: accepted
- Date: 2027-01-02

## Context

The model takes about 97% of the time of a request. A repeated question does not need it. The risk
of a cache is an answer that no longer matches the docs, the prompt or the model.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Key: hash of the whole model request (model, settings, system prompt, excerpts, question) | Any change of the docs, prompt or settings is a different key, so old entries are never used | Retrieval still runs, about 1.5 s |
| b. Key: hash of the question and the configuration | Skips retrieval too | Everything that affects the answer has to be listed by hand |
| c. Semantic: reuse the answer to a similar question | More hits | Can return the answer to a different question |

## Decision

Option a, in an SQLite file (`data/cache/answers.sqlite`, standard library).

## Consequences

- Unfinished replies are not cached.
- Evaluation scripts do not use the cache, so quality and latency are always measured on the model.
- The key holds the model's tag, not its digest. After pulling a new version under the same tag,
  use `--no-cache` or delete the file.
- Only questions typed in exactly the same way hit the cache.

# ADR-021: Request traces

- Status: accepted
- Date: 2027-01-02

## Context

To see where the time of a request goes, every request needs a record: retrieved chunks, prompt,
answer, token counts, time per stage and cost. Measured before this decision, on the 17 dev
questions (CPU) and the stage 4 run (GPU): hybrid search takes 11 ms, the reranker 1.5 s and the
model about 57 s.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. One JSON line per request in a local file | No new dependency; readable; easy to test | No ready-made viewer, the report is our own |
| b. OpenTelemetry | Industry standard; many viewers | New packages and a separate viewer, for a single process |
| c. SQLite | Easy queries | Not readable without a tool |

## Decision

Option a. `ask` appends to `data/traces/ask.jsonl`; `report` summarises a trace file.

## Consequences

- Failed requests are traced too, with the error and the tokens they used.
- Traces contain the questions as typed, so `data/traces/` is ignored by git.
- The file only grows; deleting it is safe.
- Stage times are collected with a context manager, so moving to OpenTelemetry spans later means
  changing one module.

# ADR-015: Answer and citation format

- Status: accepted
- Date: 2026-12-18

## Context

Answers must cite the retrieved chunks they rely on, so that citations can be checked against
the golden evidence and the judge can check faithfulness. Questions without an answer in the
docs (8 in golden v1) must be declined, and the refusal must be detectable without an LLM.
Generation uses a small local model.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Plain text with `[1]`, `[2]` markers pointing to numbered chunks in the prompt, parsed with a regular expression | Natural for the model; readable | A small model can break the format |
| b. JSON constrained by a schema (Ollama `format`): `{answer, citations}` | Parsing always succeeds | Constrained decoding often makes small models answer worse |
| c. Quoted text spans instead of numbers | Most precise | Small models copy text poorly; hard to verify |

## Decision

Option a. The prompt numbers the top-k chunks `[1]`..`[k]`. The model answers in plain text with
markers after the sentences they support. If the context does not contain the answer, the model
replies with a fixed refusal sentence. Markers outside `1..k` are counted as invalid; an answer
that is neither a refusal nor cites anything counts as uncited.

## Consequences

- Format failures are not hidden: the share of answers with invalid or no citations is a metric.
- Citation precision and fact coverage can be computed without an LLM, from the same evidence
  labels as retrieval (ADR-007).
- A refusal is an exact sentence, so a near-miss answer that hedges instead of refusing counts as
  an answer, which is the stricter reading.

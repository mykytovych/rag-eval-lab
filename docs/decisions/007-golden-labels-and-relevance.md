# ADR-007: Golden labels and the definition of relevance

- Status: accepted
- Date: 2026-12-15

## Context

Retrieval metrics are only as honest as the labels behind them. Labels must stay valid when the
chunking changes, because comparing chunking strategies is one of the experiments. Sections in
the corpus can be long and are then split into several chunks, of which often only one holds the
answer.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Chunk ids | Simplest metrics | Break on every chunking change; strategies cannot be compared |
| b. Page + section anchor | Independent of chunking; cheap to label | Inflates metrics: every chunk of a long section counts as relevant, even without the answer |
| c. Evidence quotes: one or two short exact phrases from the page, plus page and anchor for readability | A chunk is relevant only if it contains a quote; independent of chunking; quotes are checked against the corpus, so label typos are caught automatically | More labelling effort; a quote cut by a chunk boundary is not counted |

## Decision

Option c. The golden set is YAML. Each answerable question has one or more evidence items
`{doc_id, anchor, quote}`. Loading validates that the page exists, the anchor exists on it, the
quote occurs in that section of the cleaned page and is at most 20 words long. Matching is done
after normalisation: whitespace is collapsed and markdown marks (`*`, backticks) are dropped, so
quotes can be written as plain prose. Questions without evidence are unanswerable: retrieval metrics skip them; they are used for
refusal in stage 4.

Relevance and metrics, for a question with evidence quotes E and a ranked chunk list:

- A chunk is relevant if it is from the evidence page and contains a quote (normalised).
  R is the set of relevant chunks in the whole index.
- **recall@k**: share of quotes contained in at least one of the top k chunks. Counted per quote
  so that overlapping fixed-size windows that hold the same quote are not counted twice.
- **MRR@k**: mean of 1 / rank of the first relevant chunk in the top k (0 if none).
- **nDCG@k**: binary gains; the ideal DCG assumes min(|R|, k) relevant chunks at the top.

## Consequences

- One golden set evaluates every chunking configuration.
- Quotes of at most 20 words (about 26 tokens) fit inside the 32-token overlap of the fixed
  strategy, so every quote is wholly inside at least one window. The heading strategy splits only
  at paragraph or line boundaries, except for single lines longer than the chunk.
- A quote that no chunk contains is reported as unreachable rather than silently lowering recall.
- Labelling takes longer: each quote is copied from the cleaned page.

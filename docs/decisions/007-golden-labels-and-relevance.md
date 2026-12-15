# ADR-007: Golden labels and the definition of relevance

- Status: accepted, revised the same day (see Revision)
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
| c. Evidence quotes: short exact phrases from the page, plus page and anchor for readability | A chunk is relevant only if it contains a quote; independent of chunking; quotes are checked against the corpus, so label typos are caught automatically | More labelling effort; a quote cut by a chunk boundary is not counted |

## Decision

Option c, with evidence organised as facts that can be stated in several places. The golden set
is YAML:

```yaml
- id: v0-q08
  question: How do I send a notification email after returning the response?
  evidence:                      # every fact is needed
    - alternatives:              # any one location is enough
        - {doc_id: tutorial/background-tasks.md, anchor: background-tasks, quote: "..."}
        - {doc_id: tutorial/background-tasks.md, anchor: caveat, quote: "..."}
```

A location is an alternative only if its section answers the question on its own, not if it is
merely on topic. Loading validates every location: the page exists, the anchor exists on it, the
quote occurs in that section of the cleaned page and is at most 20 words long. Matching is done
after normalisation: whitespace is collapsed and markdown marks (`*`, backticks) are dropped, so
quotes can be written as plain prose. Questions without evidence are unanswerable: retrieval
metrics skip them; they are used for refusal in stage 4.

Relevance and metrics, for a question with facts F and a ranked chunk list:

- A chunk states a fact if it is from the page of one of the fact's locations and contains that
  location's quote (normalised). A chunk is relevant if it states any fact.
- **recall@k**: share of facts stated by at least one of the top k chunks. Counted per fact, so
  overlapping fixed-size windows and alternative locations are not counted twice.
- **MRR@k**: mean of 1 / rank of the first relevant chunk in the top k (0 if none).
- **nDCG@k**: a rank gains 1 if its chunk states a fact that no higher-ranked chunk stated; the
  ideal ranking states one new fact per rank, so IDCG covers min(|F|, k) ranks. With one fact
  this is 1 / log2(rank + 1) of the first chunk that states it.

## Revision

The first version had one quote per piece of evidence, all of them required, and nDCG with binary
gains over every chunk containing a quote. Error analysis on golden v0 showed that three of the
four questions with zero recall were label errors: the retrievers returned sections that answer
the question, but not the single section that had been labelled. The labels were systematically
undercounting correct retrievals. Alternatives fix that, and nDCG had to become fact-level
because binary gains would penalise a system for not returning every alternative.

Alternatives are found by pooling, as in TREC: the top 10 results of every retriever on every
index are reviewed and each section that answers the question is added.

## Consequences

- One golden set evaluates every chunking configuration.
- Quotes of at most 20 words (about 26 tokens) fit inside the 32-token overlap of the fixed
  strategy, so every quote is wholly inside at least one window. The heading strategy splits only
  at paragraph or line boundaries, except for single lines longer than the chunk.
- A location that no chunk contains is reported as unreachable rather than silently lowering
  recall.
- Pooling can only add sections that some system retrieved; an answering section that no system
  found in its top 10 stays unlabelled. Metrics are therefore still a lower bound, and the pool
  grows as systems are added.
- If one chunk states two facts, nDCG for that question cannot reach 1. This is rare (most
  questions have one fact) and accepted for a simpler definition.
- Labelling takes longer: each location is copied from the cleaned page.

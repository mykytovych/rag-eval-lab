# ADR-004: Chunking strategies and size unit

- Status: accepted
- Date: 2026-12-15

## Context

Two chunking strategies are required and will be compared as an experiment axis: fixed-size
with overlap, and heading-aware. The embedding model accepts at most 512 tokens including its
two special tokens; anything longer is truncated without warning, which silently drops content
from the index.

## Options (size unit)

| Option | Pros | Cons |
|---|---|---|
| a. Tokens of the embedding model's tokenizer | Guarantees no chunk exceeds the model limit | Chunker depends on a length function (passed in as a parameter; tests use a simple one) |
| b. Characters | Simplest | The real limit is in tokens, so silent truncation is possible |

## Decision

Option a. Both chunkers take a `count_tokens` function. The ingest pipeline rejects a
configuration whose `max_tokens` exceeds the embedder's limit.

- Text is split into blocks: paragraphs separated by blank lines, with fenced code blocks kept
  whole. A block longer than `max_tokens` is split by lines, then by words as a last resort.
- **fixed**: blocks of the whole document are packed greedily up to `max_tokens`; the next
  chunk starts with trailing blocks of the previous one that fit in `overlap` tokens.
  Starting values 256 / 32.
- **heading**: H1-H3 headings are section boundaries (H4 and deeper stay inside their section as
  text). Each section is packed up to `max_tokens` with no overlap. Every chunk starts with a
  breadcrumb of the heading path, for example `First Steps > Recap, step by step > Step 3`.
  Starting value 384.

Each chunk records the heading anchors of the sections it covers.

## Consequences

- No chunk is ever truncated by the embedder.
- The heading strategy differs from the fixed one in two ways at once (section boundaries and
  breadcrumbs), so an experiment comparing them measures the combined effect.
- Very short sections become very short chunks; they are not merged.
- Sizes are tuned in stage 3 with the experiment runner, not here.

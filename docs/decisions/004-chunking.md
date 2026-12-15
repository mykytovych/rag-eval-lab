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

Option a. Both chunkers take a `token_spans` function that returns the character span of every
token (the tokenizer reports these offsets), so text is cut exactly at token boundaries. The
ingest pipeline rejects a configuration whose `max_tokens` exceeds the embedder's limit.

- **fixed**: a sliding window of `max_tokens` tokens over the whole page with a stride of
  `max_tokens - overlap`, ignoring structure. This is the naive baseline. Packing whole
  paragraphs was rejected: with a 32-token overlap most paragraphs would not fit, so the overlap
  would usually be zero. Starting values 256 / 32.
- **heading**: H1-H3 headings are section boundaries (H4 and deeper stay inside their section as
  text). A section is split into blocks (paragraphs, with fenced code blocks kept whole) that are
  packed greedily up to `max_tokens` with no overlap. A block that is too long is split by lines,
  then by token windows. Every chunk starts with a breadcrumb of the heading path, for example
  `First Steps > Recap, step by step > Step 3`. Starting value 384.

Each chunk records the heading anchors of the sections it covers.

## Consequences

- No chunk is ever truncated by the embedder. A window cut out by token offsets can re-tokenise
  into more tokens than it spanned when it starts inside a word, so every such window is
  re-counted and trimmed at a token boundary until it fits. (Found when a 510-token fixed chunk
  became 511 tokens and the embedder refused it.)
- The heading strategy differs from the fixed one in two ways at once (section boundaries and
  breadcrumbs), so an experiment comparing them measures the combined effect.
- Very short sections become very short chunks; they are not merged.
- Sizes are tuned in stage 3 with the experiment runner, not here.

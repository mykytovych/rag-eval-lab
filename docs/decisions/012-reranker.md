# ADR-012: Cross-encoder reranker

- Status: accepted
- Date: 2026-12-15

## Context

A cross-encoder scores a query and a passage together, which is more accurate than comparing
two independent embeddings but too slow to run over the whole index. It is used to reorder the
top candidates of a first-stage retriever. It must satisfy ADR-002 and run on CPU.

## Options

| Model | License | ONNX size | Notes |
|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L6-v2 | Apache-2.0 | 91 MB | BERT, 22M parameters, fast on CPU; trained on MS MARCO web search, so there may be a domain gap on documentation |
| mixedbread-ai/mxbai-rerank-xsmall-v1 | Apache-2.0 | 284 MB | DeBERTa, newer, three times larger |
| BAAI/bge-reranker-base | MIT | 1.1 GB | Strongest of the three, slow on this CPU |
| jinaai/jina-reranker-v1-turbo-en | Apache-2.0 | - | Excluded: needs custom code |

## Decision

`cross-encoder/ms-marco-MiniLM-L6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`,
run on ONNX Runtime like the embedder (ADR-005): `onnx/model.onnx` and `tokenizer.json`
downloaded from the pinned revision and verified by SHA-256. The reranker reorders the top 30
candidates of the first-stage retriever; the score is the model's single relevance logit.
Query-passage pairs are truncated to 512 tokens by cutting the passage.

## Consequences

- Reranking is an experiment axis: on or off for any first-stage retriever.
- Adds about 30 cross-encoder evaluations per query; latency is measured in stage 5.
- Passages longer than the limit lose their tail when scored; with chunks of at most 512
  embedding tokens this only affects the largest chunk size.

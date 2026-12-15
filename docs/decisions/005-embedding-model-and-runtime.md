# ADR-005: Embedding model and runtime

- Status: accepted
- Date: 2026-12-15

## Context

Embeddings must be computed locally, offline, at zero cost, on CPU by default, and loaded in a
way that satisfies the security baseline (ADR-002): no pickle weights, no custom code, pinned
revision.

## Model

`BAAI/bge-small-en-v1.5`: MIT, 384 dimensions, 512-token limit, plain BERT architecture with no
custom code. The official repository ships `model.safetensors` and `onnx/model.onnx`. Pinned to
commit `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Alternatives considered: `all-MiniLM-L6-v2`
(faster, shorter context) and `snowflake-arctic-embed-s` (a candidate for a second model in the
experiments).

## Options (runtime)

| Option | Pros | Cons |
|---|---|---|
| a. sentence-transformers | Industry standard, least own code | Requires torch, transformers, scipy and scikit-learn; torch from PyPI on Linux pulls about 2 GB of CUDA libraries into Docker and CI |
| b. fastembed | Light, no torch, includes rerankers | No documented way to pin a model revision; models may come from Qdrant mirrors rather than the author, which conflicts with ADR-002 |
| c. onnxruntime + tokenizers directly | Few dependencies (`onnxruntime`, `tokenizers`, `huggingface-hub`, `numpy`); pinned revision; files verified by SHA-256; ONNX is a computation graph, not pickle | About 50 lines of own code (tokenization, CLS pooling, normalization) whose correctness we own and test |

## Decision

Option c. Files `onnx/model.onnx` and `tokenizer.json` are downloaded from the pinned revision
into `data/models/` and their SHA-256 is checked against values recorded in the code. Embeddings
are the CLS token of the last hidden state, L2-normalized, as in the model's reference usage.

## Consequences

- Small install and container footprint; no GPU needed for a corpus of this size.
- If pooling or normalization were wrong, retrieval would degrade quietly. Tests check the
  output shape, unit norm, and that related sentences are closer than unrelated ones.
- A cross-encoder reranker (stage 3) can be added the same way.

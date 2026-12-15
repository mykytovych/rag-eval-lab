# rag-eval-lab

Question answering over the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs)
where quality is measured, not assumed.

The point of this project is not the chatbot. It is the evaluation harness around it:
a reviewed golden dataset, retrieval and generation metrics, a YAML-driven experiment
runner, cost/latency tracing, caching and a CI regression gate.

Everything runs locally and offline at zero cost: local embeddings and a local LLM served by
Ollama (see [ADR-001](docs/decisions/001-local-llm-via-ollama.md)).

> **Status:** stage 3 of 7: experiment runner with confidence intervals and a cross-encoder
> reranker; the 60-question test set is being labelled. No answers yet.

## Usage

```bash
uv sync --locked
uv run rag-eval-lab ingest                                            # heading-aware, 384 tokens
uv run rag-eval-lab ingest --strategy fixed --max-tokens 256 --overlap 32
```

The first run downloads the pinned docs snapshot (about 4 MB, via git) and the embedding model
(about 135 MB, SHA-256 verified) into `data/`. Each configuration gets its own index in
`data/index/<strategy>-<size>[-<overlap>]/`. Re-running is incremental: only pages whose cleaned
text changed are re-chunked and re-embedded.

Evaluate one retriever (`bm25`, `dense` or `hybrid`, optionally with `--rerank`) on a golden
set, or a whole experiment grid from a YAML file:

```bash
uv run rag-eval-lab eval --index heading-384 --retriever hybrid --rerank
uv run rag-eval-lab eval --config experiments/stage3_dev.yaml
```

The golden set is first validated against the corpus: every evidence quote must occur in its
labelled section ([ADR-007](docs/decisions/007-golden-labels-and-relevance.md)). Every run
reports recall@5, recall@10, MRR@10 and nDCG@10. An experiment builds missing indexes, then
writes one JSON per run and a `comparison.md` with 95% paired bootstrap intervals to
`results/<experiment>/` ([ADR-011](docs/decisions/011-confidence-intervals.md),
[ADR-013](docs/decisions/013-experiment-runner.md)). The reranker
(`cross-encoder/ms-marco-MiniLM-L6-v2`, about 91 MB) is downloaded on first use.

Golden sets: `data/golden/golden_v0.yaml` is the 15-question dev set used for tuning and error
analysis; `golden_v1.yaml` is the test set, written from a seeded random sample of sections
(`scripts/sample_sections.py`) with alternatives found by pooling
(`scripts/pool_candidates.py`), see [ADR-010](docs/decisions/010-golden-v1.md).

Known limitation: the reuse check compares page content and chunking settings, not the chunking
code. After changing the chunker, delete `data/index/<name>/` to rebuild it.

## Development

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python 3.12 itself.

```bash
uv sync --locked          # install exactly what uv.lock pins, with hash checks
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest             # embedder tests are skipped until the model is downloaded
```

## Security

Security of the developer machine is a first-class requirement; the baseline is described in
[ADR-002](docs/decisions/002-security-baseline.md).

## Design decisions

Architecture decision records live in [docs/decisions](docs/decisions/).

## License

- Code: MIT, see [LICENSE](LICENSE).
- Corpus: the FastAPI documentation, MIT License, Copyright (c) 2018 Sebastián Ramírez. It is
  downloaded at commit `37949d8` (tag `0.168.1`) and not redistributed in this repository.
- Embedding model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
  MIT License, downloaded at a pinned revision.
- Reranker: [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
  Apache-2.0, downloaded at a pinned revision.

# rag-eval-lab

Question answering over the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs)
where quality is measured, not assumed.

The point of this project is not the chatbot. It is the evaluation harness around it:
a reviewed golden dataset, retrieval and generation metrics, a YAML-driven experiment
runner, cost/latency tracing, caching and a CI regression gate.

Everything runs locally and offline at zero cost: local embeddings and a local LLM served by
Ollama (see [ADR-001](docs/decisions/001-local-llm-via-ollama.md)).

> **Status:** stage 2 of 7: BM25, dense and hybrid retrieval with retrieval metrics on a
> 15-question development set. No answers yet.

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

Evaluate a retriever (`bm25`, `dense` or `hybrid`) on the golden set:

```bash
uv run rag-eval-lab eval --index heading-384 --retriever hybrid --k 10
```

The golden set is first validated against the corpus: every evidence quote must occur in its
labelled section ([ADR-007](docs/decisions/007-golden-labels-and-relevance.md)).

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

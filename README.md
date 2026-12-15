# rag-eval-lab

Question answering over the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs)
where quality is measured, not assumed.

The point of this project is not the chatbot. It is the evaluation harness around it:
a reviewed golden dataset, retrieval and generation metrics, a YAML-driven experiment
runner, cost/latency tracing, caching and a CI regression gate.

Everything runs locally and offline at zero cost: local embeddings and a local LLM served by
Ollama (see [ADR-001](docs/decisions/001-local-llm-via-ollama.md)).

> **Status:** stage 0 of 7: repository skeleton, tooling and CI. Nothing functional yet.

## Development

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python 3.12 itself.

```bash
uv sync --locked          # install exactly what uv.lock pins, with hash checks
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Security

Security of the developer machine is a first-class requirement; the baseline is described in
[ADR-002](docs/decisions/002-security-baseline.md).

## Design decisions

Architecture decision records live in [docs/decisions](docs/decisions/).

## License

Code: MIT, see [LICENSE](LICENSE). Corpus license will be recorded here in stage 1.

# rag-eval-lab

Question answering over the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs)
where quality is measured, not assumed.

The point of this project is not the chatbot. It is the evaluation harness around it:
a reviewed golden dataset, retrieval and generation metrics, a YAML-driven experiment
runner, cost/latency tracing, caching and a CI regression gate.

Everything runs locally and offline at zero cost: local embeddings and a local LLM served by
Ollama (see [ADR-001](docs/decisions/001-local-llm-via-ollama.md)).

> **Status:** stage 4 of 7, in progress: retrieval is measured on a reviewed 60-question test set
> (results below), and `ask` answers with sources. The first check of the LLM judge against 30
> manual labels shows that it is too lenient (it caught 1 of 9 wrong answers, Cohen's kappa 0.15),
> so its scores are not reported as answer quality.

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

Ask a question. Answers come from a local model served by Ollama in Docker, bound to `127.0.0.1`
([compose.yaml](compose.yaml); it expects an NVIDIA GPU). The image is about 3.5 GB and the model
2.2 GB ([ADR-018](docs/decisions/018-generator-model.md)):

```bash
docker compose up -d
docker compose exec ollama ollama pull granite4.2:3b
uv run rag-eval-lab ask "How do I return a 404 error to the client?"
```

The answer cites numbered excerpts and lists their pages; if the docs do not cover the question,
it says so ([ADR-015](docs/decisions/015-answer-and-citation-format.md)). Expect about a minute
per answer on a 4 GB GPU.

Evaluate one retriever (`bm25`, `dense` or `hybrid`, optionally with `--rerank`) on a golden
set, or a whole experiment grid from a YAML file:

```bash
uv run rag-eval-lab eval --index heading-384 --retriever hybrid --rerank
uv run rag-eval-lab eval --config experiments/stage3_test.yaml
```

The golden set is first validated against the corpus: every evidence quote must occur in its
labelled section ([ADR-007](docs/decisions/007-golden-labels-and-relevance.md)). Every run
reports recall@5, recall@10, MRR@10 and nDCG@10. An experiment builds missing indexes, then
writes one JSON per run and a `comparison.md` with 95% paired bootstrap intervals to
`results/<experiment>/` ([ADR-011](docs/decisions/011-confidence-intervals.md),
[ADR-013](docs/decisions/013-experiment-runner.md)). The reranker
(`cross-encoder/ms-marco-MiniLM-L6-v2`, about 91 MB) is downloaded on first use.

Golden sets: `data/golden/golden_v0.yaml` is the 17-question dev set used for tuning and error
analysis (`experiments/stage3_dev.yaml`). `golden_v1.yaml` is the test set: 60 questions (52
answerable, 8 without an answer in the docs), written from a seeded random sample of sections
(`scripts/sample_sections.py`), with alternative evidence found by pooling every run
(`scripts/pool_candidates.py`), see [ADR-010](docs/decisions/010-golden-v1.md). Each question has
a kind: lexical (shares the section's wording), paraphrase, multi-fact, unanswerable or near miss.

## Results: retrieval (stage 3)

Golden v1, 52 answerable questions, top 10 chunks per question, means with 95% paired bootstrap
intervals. Selected runs; all 30 are in
[results/stage3_test/comparison.md](results/stage3_test/comparison.md).

| run | recall@10 | nDCG@10 | Δ nDCG@10 vs BM25 |
|---|---|---|---|
| BM25, heading chunks of 384 tokens (baseline) | 0.83 [0.72, 0.92] | 0.68 [0.57, 0.78] | |
| dense (bge-small-en-v1.5) | 0.84 [0.73, 0.92] | 0.71 [0.61, 0.80] | +0.03 [-0.07, 0.13] |
| hybrid (BM25 + dense, RRF) | 0.88 [0.78, 0.95] | 0.74 [0.64, 0.82] | +0.06 [0.00, 0.11] |
| hybrid + cross-encoder reranker (best) | 0.91 [0.84, 0.97] | 0.76 [0.67, 0.84] | +0.08 [0.01, 0.16] |

nDCG@10 by question kind for the same runs:

| run | lexical (n=20) | paraphrase (n=23) | multi-fact (n=9) |
|---|---|---|---|
| BM25 | 0.91 [0.83, 0.98] | 0.57 [0.41, 0.73] | 0.43 [0.22, 0.66] |
| dense | 0.89 [0.81, 0.96] | 0.61 [0.44, 0.78] | 0.53 [0.31, 0.73] |
| hybrid | 0.96 [0.91, 1.00] | 0.62 [0.47, 0.77] | 0.52 [0.28, 0.75] |
| hybrid + reranker | 0.96 [0.91, 1.00] | 0.63 [0.49, 0.76] | 0.64 [0.44, 0.83] |

What this shows:

- Every system finds lexical questions (0.9 or more). The real differences, and the real
  weakness, are paraphrased (about 0.6) and multi-fact questions.
- Hybrid search with the reranker is the best run, but only 3 of the 29 runs beat the BM25
  baseline with an interval that does not go below zero. Most differences in the grid are noise
  at this sample size.
- Chunking matters per kind: large fixed windows (510 tokens) reach the highest multi-fact
  scores (up to 0.72), where both facts often sit in one chunk, but lose on lexical ones (0.71
  to 0.89, against 0.96 for the best heading-based runs).
- The dev set misled: its best run (heading-510 dense with the reranker) is mid-table on the test
  set, at 0.70. That is why reported numbers come only from the test set.

## Limitations

- **Small test set.** 52 answerable questions give nDCG@10 intervals of about ±0.09, and up to
  ±0.24 for the 9 multi-fact questions. Differences smaller than that are not established.
- **Questions are written from the sampled section.** They share its vocabulary, which favours
  BM25 (0.91 on lexical questions). The paraphrase quota and the per-kind table make this
  visible, but do not remove it.
- **One reviewer.** Questions and evidence were drafted with an AI assistant and reviewed by one
  person; there is no second annotator and no agreement measure.
- **Pooled evidence.** Alternative evidence comes from the sections that the 30 evaluated runs
  retrieved. A section that answers a question but that no run retrieved is not labelled, so a
  new system that finds it would be scored too low.
- **Unanswerable questions are not scored yet.** The 8 unanswerable and near-miss questions have
  nothing to retrieve; they matter for generation (stage 4), where the system should decline.
- **One docs snapshot, English only.** FastAPI 0.168.1. The docs themselves can be outdated: one
  drafted question was dropped because the docs claim an error that does not happen on Python
  3.10+.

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
- Generator and judge: `granite4.2:3b` and `qwen3:4b` from the Ollama library, both Apache-2.0.
- Reranker: [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
  Apache-2.0, downloaded at a pinned revision.

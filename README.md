# rag-eval-lab

Question answering over the [FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs)
where quality is measured, not assumed.

The point of this project is not the chatbot. It is the evaluation harness around it:
a reviewed golden dataset, retrieval and generation metrics, a YAML-driven experiment
runner, cost/latency tracing, caching and a CI regression gate.

Everything runs locally and offline at zero cost: local embeddings and a local LLM served by
Ollama (see [ADR-001](docs/decisions/001-local-llm-via-ollama.md)).

> **Status:** stage 6 of 7 done. Retrieval and generation are measured on a reviewed 60-question
> test set (results below), and `ask` answers with sources. The LLM judge failed its check against
> manual labels, so answer quality is reported from the labels, not from the judge. Requests are
> traced, and repeated work is cached. CI fails when retrieval quality drops.

## Usage

```bash
uv sync --locked
uv run rag-eval-lab ingest                                            # heading-aware, 384 tokens
uv run rag-eval-lab ingest --strategy fixed --max-tokens 256 --overlap 32
```

The first run downloads the pinned docs snapshot (about 4 MB, via git) and the embedding model
(about 135 MB, SHA-256 verified) into `data/`. Each configuration gets its own index in
`data/index/<strategy>-<size>[-<overlap>]/`. Re-running is incremental: only pages whose cleaned
text changed are re-chunked and re-embedded. Embeddings are also cached by content, so another
configuration does not embed the same chunk again
([ADR-024](docs/decisions/024-embedding-cache.md)).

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

An identical request is answered from a local cache; `--no-cache` asks the model again
([ADR-023](docs/decisions/023-answer-cache.md)). Every request is traced to
`data/traces/ask.jsonl`, which stays on your machine: it holds the questions as typed. Summarise
latency, tokens, estimated cost and cache hit rate with:

```bash
uv run rag-eval-lab report
uv run rag-eval-lab report --traces results/stage5_latency/traces.jsonl   # the run reported below
```

The same over HTTP, `POST /ask` on `127.0.0.1:8000` ([ADR-025](docs/decisions/025-ask-api.md)).
Run `rag-eval-lab ingest` once first; the container mounts its models and index
([ADR-026](docs/decisions/026-app-image.md)):

```bash
docker compose --profile api up -d --build                                # Ollama and the API
uv run uvicorn rag_eval_lab.api:create_app_from_env --factory             # or the API without Docker
curl -H "Content-Type: application/json" -d '{"question": "How do I return a 404?"}' \
  http://127.0.0.1:8000/ask
```

The response holds the answer, its sources, whether it was refused or cached, and the time. 503
means that Ollama cannot be used, 504 that the model did not finish. Settings are in
[.env.example](.env.example).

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

CI runs the retrieval evaluation on every pull request and fails if nDCG@10 or recall@10 falls more
than 0.02 below [experiments/baseline.yaml](experiments/baseline.yaml)
([ADR-027](docs/decisions/027-ci-regression-gate.md)). The same check locally:

```bash
uv run rag-eval-lab eval --golden data/golden/golden_v1.yaml --rerank --baseline experiments/baseline.yaml
```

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

## Results: generation (stage 4)

`granite4.2:3b` answers the 60 questions of golden v1 from the top 5 chunks of the best retriever
(hybrid + reranker). Raw answers, labels and verdicts are in
[results/stage4_test](results/stage4_test).

Checks that need no LLM:

| check | result |
|---|---|
| answerable questions answered | 47 of 52; 4 replies hit the length limit, 1 was refused |
| questions without an answer refused | 6 of 8 |
| answers without a citation, or citing an excerpt that does not exist | 0 of 47 |
| cited excerpts that hold labelled evidence | 0.71 [0.60, 0.81] |
| labelled facts found in the cited excerpts | 0.75 [0.63, 0.86] |
| time per question on a 4 GB GPU | median 59 s, maximum 212 s |

30 of the 49 written answers, drawn in proportion to the question kinds, were labelled by hand
without seeing the judge's verdicts ([ADR-017](docs/decisions/017-judge-validation.md)):

| manual labels | all (n=30) | lexical (n=11) | paraphrase (n=13) | multi-fact (n=5) |
|---|---|---|---|---|
| correct | 0.70 [0.53, 0.87] | 11 | 8 | 2 |
| every claim supported by the cited excerpts | 0.80 [0.63, 0.93] | 10 | 10 | 3 |

The 30th answer is to a near-miss question, v1-u02, and labelling it exposed a mistake in the
golden set. Its reference says that the docs do not give the Argon2 parameters, but the model found
them inside an example password hash (`m=65536,t=3,p=4`). The answer is counted as incorrect here,
as the reference says; the golden set is not changed after the fact.

**Can an LLM judge replace the labels? Not this one.** `qwen3:4b` graded the same 30 answers:

| | correct | grounded |
|---|---|---|
| agreement with the labels | 0.73 [0.57, 0.87] | 0.87 [0.73, 0.97] |
| Cohen's kappa (0 is chance, 1 is full agreement) | 0.15 [0.00, 0.44] | 0.44 [0.00, 0.87] |
| bad answers it caught | 1 of 9 | 2 of 6 |

What this shows:

- The judge would have reported 97% correct where the labels say 70%. Its plain agreement of 0.73
  looks acceptable only because most answers are correct; kappa and the caught answers show the
  problem. Its scores are therefore indicative only and decide nothing
  ([ADR-020](docs/decisions/020-use-of-the-judge.md)).
- The one bad answer that the judge caught is v1-u02, whose reference is wrong. Without it the
  judge called all 29 other answers correct, and its kappa is 0.
- Generation has the same weak spot as retrieval: all 11 lexical answers are correct, but only 10
  of the 18 paraphrase and multi-fact ones.
- A citation is not a proof. Every answer cites something, yet 6 of 30 contain a claim that the
  cited text does not support.

## Results: latency, cost and caches (stage 5)

20 questions of golden v1, each asked twice, the first time with an empty answer cache
(`scripts/trace_workload.py`, GTX 1650 Ti with 4 GB):

| | p50 | p95 |
|---|---|---|
| sent to the model (n=22), total | 76.6 s | 234 s |
| retrieval, of which nearly all is the reranker on the CPU | 2.2 s | 2.7 s |
| generation | 74.5 s | 232 s |
| from the cache (n=18), total | 1.8 s | 2.9 s |
| reply tokens, reasoning included | 1622 | 4096 |

- **The model is the bottleneck:** 97% of the time. Answers are at most four sentences, so most of
  the 1622 tokens are reasoning that the user never sees.
- **The slowest requests are the failed ones.** 3 of the 22 hit the reply limit of 4096 tokens
  after about four minutes. They are not cached. One of the two questions concerned failed again
  when it was repeated, the other was answered.
- **Estimated cost: $0.55 per 1000 requests without the cache**, 84% of it for reply tokens. This
  is what the tokens would cost at the list price of a larger hosted Granite model
  ([ADR-022](docs/decisions/022-cost-estimate.md)); running locally costs nothing.
- **Embedding cache:** building the `heading-510` index after `heading-384` took 77% of its
  vectors from the cache: 49 s, against 157 s for the first index. Over all five indexes of
  stage 3, 29% of the chunks repeat.

## Limitations

- **CI checks retrieval only.** Answers need a GPU and, as the judge is not reliable, a human. A
  change that makes the answers worse but keeps retrieval intact passes.
- **The API is for local use.** It has no authentication or rate limit and keeps the connection open
  while the model works, which takes one to four minutes.
- **Latency is from one laptop.** 22 model requests are few for a p95; here it is set by the
  unfinished replies. Speed also varies between runs: the median was 59 s in stage 4, on all 60
  questions and with the same model and settings.
- **The cache hit rate is not a finding.** The 45% in the stage 5 report follows from asking every
  question twice. Real users rarely type a question in exactly the same way.
- **Answer quality rests on 30 labels.** The interval for correct answers is 0.53 to 0.87. The
  share is among written answers only; refused and unfinished questions are not in it.
- **No automatic measure of correctness.** After a change of the model or the prompt, answers have
  to be labelled by hand again.
- **Generation is not exactly reproducible.** Even at temperature 0 with a fixed seed, the models'
  reasoning varies between runs, and one answer got different judge verdicts in two runs.
- **Small test set.** 52 answerable questions give nDCG@10 intervals of about ±0.09, and up to
  ±0.24 for the 9 multi-fact questions. Differences smaller than that are not established.
- **Questions are written from the sampled section.** They share its vocabulary, which favours
  BM25 (0.91 on lexical questions). The paraphrase quota and the per-kind table make this
  visible, but do not remove it.
- **One reviewer.** Questions and evidence were drafted with an AI assistant and reviewed by one
  person, who also labelled the 30 answers; there is no second annotator, so the reviewer's own
  mistakes are not measured.
- **Pooled evidence.** Alternative evidence comes from the sections that the 30 evaluated runs
  retrieved. A section that answers a question but that no run retrieved is not labelled, so a
  new system that finds it would be scored too low.
- **Few questions without an answer.** There are only 8, so "6 of 8 refused" is a rough sign, not
  a rate. One of the two that were not refused is v1-u02, which the docs do answer.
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
[ADR-002](docs/decisions/002-security-baseline.md). Among others: dependencies are locked with hashes
and audited in CI, containers run without root or extra privileges and listen on `127.0.0.1` only,
and the telemetry that ONNX Runtime sends by default on Linux is switched off.

## Design decisions

Architecture decision records live in [docs/decisions](docs/decisions/).

## License

- Code: MIT, see [LICENSE](LICENSE).
- Corpus: the FastAPI documentation, MIT License, Copyright (c) 2018 Sebastián Ramírez. It is
  downloaded at commit `37949d8` (tag `0.168.1`). This repository holds only the excerpts quoted
  in the golden sets and in `results/`.
- Embedding model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
  MIT License, downloaded at a pinned revision.
- Generator and judge: `granite4.2:3b` and `qwen3:4b` from the Ollama library, both Apache-2.0.
- Reranker: [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
  Apache-2.0, downloaded at a pinned revision.

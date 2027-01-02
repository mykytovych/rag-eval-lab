# rag-eval-lab

[![CI](https://github.com/mykytovych/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mykytovych/rag-eval-lab/actions/workflows/ci.yml)

A question-answering system over the
[FastAPI documentation](https://github.com/fastapi/fastapi/tree/master/docs) where quality is
measured, not assumed. The point is not the chatbot but the evaluation around it: a reviewed test
set, metrics with confidence intervals, an LLM judge that is itself checked against a human,
request traces, and a CI job that fails when search quality drops.

It runs on a laptop at no cost: local embeddings, a local LLM, no paid API. Internet is needed only
for the first downloads.

## Results at a glance

| Question | Answer |
|---|---|
| Does the search find the right text? | recall@10 **0.91** [0.84, 0.97], nDCG@10 **0.76** [0.67, 0.84] |
| Does hybrid search with a reranker beat plain BM25? | Yes, nDCG@10 by **+0.08** [0.01, 0.16] |
| Are the answers correct? | **70%** [53%, 87%] of 30 answers labelled by hand |
| Are they supported by what they cite? | **80%** [63%, 93%] of the same answers |
| Can the LLM judge replace the labels? | **No.** It caught 1 of 9 wrong answers; Cohen's kappa is 0.15 |
| How long does an answer take on a 4 GB GPU? | median **77 s**, p95 234 s; 1.8 s from the cache |

Three findings that only measuring could show:

- **The judge looked fine until it was checked.** It agreed with the labels on 73% of the answers,
  yet only because most answers are correct. It would have reported 97% correct instead of 70%.
- **The dev set misled.** Its best configuration is mid-table on the test set.
- **Rephrased questions are the weak spot.** Answers to questions in the wording of the docs were
  correct 11 times out of 11, the paraphrased and multi-fact ones 10 out of 18.

All tables and how to read them: [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart TB
    subgraph answering [Answering a question]
        docs[FastAPI docs<br/>pinned commit] --> chunks[Chunking<br/>by headings, 384 tokens]
        chunks --> index[(Index<br/>vectors and text)]
        question([Question<br/>CLI or POST /ask]) --> search[BM25 + dense search<br/>fused by rank]
        index --> search
        search --> rerank[Cross-encoder<br/>reranker]
        rerank -->|top 5 chunks| cache{Answer<br/>cache}
        cache -->|miss| llm[granite4.2:3b<br/>in Ollama]
        cache -->|hit| answer([Answer with sources<br/>or a refusal])
        llm --> answer
        answer --> traces[(Traces)] --> report[report:<br/>latency, cost, hit rate]
    end
    subgraph evaluation [Evaluation]
        golden[Golden set<br/>60 questions] --> metrics[Retrieval metrics<br/>with intervals]
        metrics --> gate[CI gate]
        golden --> checks[Answer checks<br/>without an LLM]
        labels[30 blind<br/>manual labels] --> agreement[Agreement:<br/>accuracy, kappa]
        judge[LLM judge<br/>qwen3:4b] --> agreement
    end
    rerank -.-> metrics
    answer -.-> checks
    answer -.-> labels
    answer -.-> judge
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and git; uv installs the pinned Python itself. Without a
GPU you can build the index and run the whole retrieval evaluation:

```bash
uv sync --locked
uv run rag-eval-lab ingest     # downloads the docs and the embedding model, builds the index
uv run rag-eval-lab eval --golden data/golden/golden_v1.yaml --rerank --baseline experiments/baseline.yaml
```

Answers need Docker and an NVIDIA GPU. The Ollama image is about 3.5 GB, the model 2.2 GB:

```bash
docker compose up -d
docker compose exec ollama ollama pull granite4.2:3b
uv run rag-eval-lab ask "How do I return a 404 error to the client?"
```

```text
Raise an HTTPException with status_code=404 (as shown in excerpt [2]) to indicate a missing item [2].
The client will then receive an HTTP 404 response and a JSON body containing the detail you provided
(as described in excerpt [3]) [3].

Sources:
[2] tutorial/handling-errors.md#raise-an-httpexception-in-your-code
[3] tutorial/handling-errors.md#the-resulting-response
```

A guided tour of about five minutes: [docs/demo.md](docs/demo.md).

## Commands

| Command | What it does |
|---|---|
| `rag-eval-lab ingest` | Builds or updates an index; only changed pages are embedded again |
| `rag-eval-lab ask "..."` | Answers with sources; `--no-cache` asks the model again |
| `rag-eval-lab eval` | Evaluates one retriever, or with `--config` a whole grid, on a golden set |
| `rag-eval-lab report` | p50/p95 latency, tokens, estimated cost and cache hit rate of traced requests |

Run them with `uv run`; `--help` lists the options. Requests are traced to `data/traces/ask.jsonl`,
which stays on your machine: it holds the questions as typed.

The same as an API, `POST /ask` on `127.0.0.1:8000`. Run `ingest` once first:

```bash
docker compose --profile api up -d --build                      # Ollama and the API
uv run uvicorn rag_eval_lab.api:create_app_from_env --factory   # or the API without Docker
curl -H "Content-Type: application/json" -d '{"question": "How do I return a 404?"}' \
  http://127.0.0.1:8000/ask
```

503 means that Ollama cannot be used, 504 that the model did not finish. Settings are in
[.env.example](.env.example).

## Reproduce the results

| Result | Command | Needs |
|---|---|---|
| The best retrieval run | the `eval` command of the quick start | CPU, a few minutes |
| All 30 retrieval runs | `rag-eval-lab eval --config experiments/stage3_test.yaml` | CPU |
| Judge against the labels | `python scripts/compare_labels.py results/stage4_test` | nothing, uses the saved files |
| Latency and cost | `rag-eval-lab report --traces results/stage5_latency/traces.jsonl` | nothing, uses the saved file |
| New answers | `python scripts/generate_answers.py data/golden/golden_v1.yaml OUT_DIR` | GPU, more than an hour |
| New verdicts | `python scripts/judge_answers.py data/golden/golden_v1.yaml OUT_DIR` | GPU, more than an hour; `ollama pull qwen3:4b` |

Run the commands with `uv run`. Retrieval gives the same numbers on Windows and on Linux. New answers will differ a little from the
saved ones, and new answers need new labels.

The test set is `data/golden/golden_v1.yaml`; `golden_v0.yaml` holds 17 questions for tuning. Before
every evaluation each labelled quote is checked against the docs.

## Limitations

- **Answer quality rests on 30 labels.** The interval for correct answers is 0.53 to 0.87. The
  share is among written answers only; refused and unfinished questions are not in it.
- **No automatic measure of correctness.** After a change of the model or the prompt, answers have
  to be labelled by hand again.
- **CI checks retrieval only.** Answers need a GPU and, as the judge is not reliable, a human. A
  change that makes the answers worse but keeps retrieval intact passes.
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
- **Generation is not exactly reproducible.** Even at temperature 0 with a fixed seed, the models'
  reasoning varies between runs, and one answer got different judge verdicts in two runs.
- **Latency is from one laptop.** 22 model requests are few for a p95; here it is set by the
  unfinished replies. Speed also varies between runs: the median was 59 s in stage 4, on all 60
  questions and with the same model and settings.
- **The cache hit rate is not a finding.** The 45% in the stage 5 report follows from asking every
  question twice. Real users rarely type a question in exactly the same way.
- **The API is for local use.** It has no authentication or rate limit and keeps the connection open
  while the model works, which takes one to four minutes.
- **One docs snapshot, English only.** FastAPI 0.168.1. The docs themselves can be outdated: one
  drafted question was dropped because the docs claim an error that does not happen on Python
  3.10+.
- **Changing the chunker needs a manual step.** The reuse check compares page content and chunking
  settings, not the chunking code: delete `data/index/<name>/` to rebuild an index.

## Design decisions

Every decision has a short record with the options, the choice and its consequences.

| Area | ADR | Decision |
|---|---|---|
| Foundations | [001](docs/decisions/001-local-llm-via-ollama.md) | Local models served by Ollama, no paid API |
|  | [002](docs/decisions/002-security-baseline.md) | Locked dependencies, pinned images, everything on `127.0.0.1`, no telemetry |
|  | [003](docs/decisions/003-corpus-source-and-scope.md) | FastAPI docs, pinned to one commit |
|  | [014](docs/decisions/014-ollama-client.md) | A small client on the standard library instead of an SDK |
| Retrieval | [004](docs/decisions/004-chunking.md) | Chunk sizes counted in tokens; fixed windows against heading-aware chunks |
|  | [005](docs/decisions/005-embedding-model-and-runtime.md) | `bge-small-en-v1.5` on ONNX Runtime, checked by SHA-256 |
|  | [006](docs/decisions/006-vector-store.md) | Exact search over files instead of a vector database |
|  | [008](docs/decisions/008-bm25.md) | Our own Okapi BM25 |
|  | [009](docs/decisions/009-hybrid-fusion.md) | Reciprocal Rank Fusion |
|  | [012](docs/decisions/012-reranker.md) | MiniLM cross-encoder over the top 30 |
| Evaluation | [007](docs/decisions/007-golden-labels-and-relevance.md) | Evidence is labelled as facts with quotes, not as chunk ids |
|  | [010](docs/decisions/010-golden-v1.md) | 60 test questions from a seeded sample; the dev set stays separate |
|  | [011](docs/decisions/011-confidence-intervals.md) | Paired percentile bootstrap |
|  | [013](docs/decisions/013-experiment-runner.md) | One YAML file describes a grid of runs |
|  | [027](docs/decisions/027-ci-regression-gate.md) | CI fails on a drop of more than 0.02 |
| Generation and judge | [015](docs/decisions/015-answer-and-citation-format.md) | `[n]` citations and one fixed refusal sentence |
|  | [018](docs/decisions/018-generator-model.md) | `granite4.2:3b`, with a limit on the reply length |
|  | [016](docs/decisions/016-llm-judge.md) | Two yes/no verdicts: correct and grounded |
|  | [019](docs/decisions/019-judge-model.md) | `qwen3:4b`, a different model family |
|  | [017](docs/decisions/017-judge-validation.md) | 30 blind manual labels |
|  | [020](docs/decisions/020-use-of-the-judge.md) | The judge decides nothing, because it agrees poorly with the labels |
| Running it | [021](docs/decisions/021-request-traces.md) | One JSON line per request |
|  | [022](docs/decisions/022-cost-estimate.md) | Token counts at the list price of a hosted model |
|  | [023](docs/decisions/023-answer-cache.md) | Keyed by a hash of the whole model request |
|  | [024](docs/decisions/024-embedding-cache.md) | Chunks are embedded once across configurations |
|  | [025](docs/decisions/025-ask-api.md) | A plain request that waits for the answer |
|  | [026](docs/decisions/026-app-image.md) | Code only; models and index are mounted read-only |

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest             # tests of the real embedder are skipped until the model is downloaded
```

CI runs the same checks, audits the dependencies for known vulnerabilities and compares retrieval
quality with the baseline. It needs no keys and no GPU: the tests use a fake LLM.

## Security

Security of the developer machine is a first-class requirement; the baseline is described in
[ADR-002](docs/decisions/002-security-baseline.md). Among others: dependencies are locked with hashes
and audited in CI, containers run without root or extra privileges and listen on `127.0.0.1` only,
and the telemetry that ONNX Runtime sends by default on Linux is switched off.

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

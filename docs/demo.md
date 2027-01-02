# Demo: five minutes

The order tells the story of the project: an answer, how good the search is, why the judge is not
trusted, what it costs, and what protects the quality.

## Before the demo

```bash
uv run rag-eval-lab ingest
docker compose up -d
uv run rag-eval-lab ask "How do I return a 404 error to the client?"
```

The model needs one to four minutes for an answer. Asking once beforehand puts the answer into the
cache. After that, steps 1 to 5 work without a GPU, and Ollama can be stopped.

## 1. An answer with sources (30 seconds)

```bash
uv run rag-eval-lab ask "How do I return a 404 error to the client?"
```

Say: the numbers in the answer point to excerpts of the docs, so every claim can be checked. If the
docs do not cover a question, the system is told to say so.

## 2. How good is the search? (1 minute)

```bash
uv run rag-eval-lab eval --golden data/golden/golden_v1.yaml --retriever bm25
uv run rag-eval-lab eval --golden data/golden/golden_v1.yaml
```

Say: the last line is the mean over 52 questions. nDCG@10 grows from 0.68 with BM25 to 0.74 with
hybrid search, and to 0.76 with the reranker. Show the intervals in [results.md](results.md): most
differences in the grid are noise at this sample size.

## 3. Why the judge is not trusted (1 minute)

```bash
uv run python scripts/compare_labels.py results/stage4_test
```

Say: 30 answers were labelled by hand, without seeing the verdicts of the judge. The judge agrees
on 73% of them, which sounds fine, but it caught only 1 of the 9 wrong answers. Kappa is 0.15. So
the project reports the labels and the judge decides nothing.

## 4. Where the time goes (30 seconds)

```bash
uv run rag-eval-lab report --traces results/stage5_latency/traces.jsonl
```

Say: almost all the time is the model. The p95 is set by replies that hit the length limit. A
repeated question comes from the cache in about two seconds.

## 5. What protects the quality (1 minute)

Switch the reranker off and compare with the baseline:

```bash
uv run rag-eval-lab eval --golden data/golden/golden_v1.yaml --baseline experiments/baseline.yaml
```

Say: the command fails, because recall@10 drops from 0.91 to 0.88. CI runs the same comparison, with
the reranker, on every pull request, so such a change cannot be merged unnoticed.

## 6. Optional: a live answer

Only with a GPU and a few minutes to talk over the wait:

```bash
uv run rag-eval-lab ask --no-cache "How do I return a 404 error to the client?"
```

## Questions to expect

- **Why is there no vector database?** There are 1372 chunks. An exact search takes milliseconds
  and adds no service to run ([ADR-006](decisions/006-vector-store.md)).
- **Why not a better judge?** A stricter prompt would have been tuned and tested on the same 30
  labels. The next honest step is a larger model or more labels
  ([ADR-020](decisions/020-use-of-the-judge.md)).
- **What would you improve first?** Paraphrased questions: they are the weak spot of both the search
  and the answers.

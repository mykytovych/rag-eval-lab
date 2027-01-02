# Results in detail

All numbers come from golden v1, the 60-question test set (52 answerable questions, 8 without an
answer in the docs). Square brackets are 95% bootstrap intervals
([ADR-011](decisions/011-confidence-intervals.md)). What the numbers do not show is listed in the
[limitations](../README.md#limitations).

Each question has a kind: **lexical** shares the wording of the docs, **paraphrase** avoids it,
**multi-fact** needs two places, **unanswerable** is not in the docs, and **near miss** sounds as if
it were.

## Retrieval

Golden v1, 52 answerable questions, top 10 chunks per question, means with 95% paired bootstrap
intervals. Selected runs; all 30 are in
[results/stage3_test/comparison.md](../results/stage3_test/comparison.md).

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

## Generation

`granite4.2:3b` answers the 60 questions of golden v1 from the top 5 chunks of the best retriever
(hybrid + reranker). Raw answers, labels and verdicts are in
[results/stage4_test](../results/stage4_test).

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
without seeing the judge's verdicts ([ADR-017](decisions/017-judge-validation.md)):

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
  ([ADR-020](decisions/020-use-of-the-judge.md)).
- The one bad answer that the judge caught is v1-u02, whose reference is wrong. Without it the
  judge called all 29 other answers correct, and its kappa is 0.
- Generation has the same weak spot as retrieval: all 11 lexical answers are correct, but only 10
  of the 18 paraphrase and multi-fact ones.
- A citation is not a proof. Every answer cites something, yet 6 of 30 contain a claim that the
  cited text does not support.

## Latency, cost and caches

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
  ([ADR-022](decisions/022-cost-estimate.md)); running locally costs nothing.
- **Embedding cache:** building the `heading-510` index after `heading-384` took 77% of its
  vectors from the cache: 49 s, against 157 s for the first index. Over all five indexes of
  stage 3, 29% of the chunks repeat.

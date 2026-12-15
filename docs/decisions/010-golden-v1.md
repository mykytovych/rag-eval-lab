# ADR-010: Golden set v1, its relation to v0 and how questions are written

- Status: accepted
- Date: 2026-12-15

## Context

Golden v0 (15 questions) was used to find label problems and to shape the label format, so
results on it are tuned to it. Its alternatives were pooled from the systems' own results, which
makes their recall optimistic. The reported results need a set that was not used for tuning and
whose questions do not come from system outputs. The labelling budget is 60 questions.

## Options (role of v0)

| Option | Pros | Cons |
|---|---|---|
| a. v0 is the dev set, v1 (60 new questions) is the test set | Tuning and error analysis on dev; the README reports test only | More labelling |
| b. Merge v0 into v1 | Less work | Format and labels were adjusted to v0, so reported numbers would be inflated |
| c. Split 60 new questions into dev and test | Classic split | Test drops to about 40 questions; wider confidence intervals |

## Options (where questions come from)

| Option | Pros | Cons |
|---|---|---|
| a. Stratified random sample of sections with a fixed seed; a question is written for each sampled section, then alternatives are pooled | Independent of retriever output; reproducible; honest coverage of the corpus | A question written while reading the text shares its words, which favours BM25 |
| b. Questions written "as a user" without the docs | Most realistic | Many fall outside the corpus or are vague |
| c. Synthetic questions from a local LLM | Scales | No LLM until stage 4, and a small local one writes weak questions |

## Decision

v0 stays the dev set; v1 is a new test set of 60 questions written from a stratified random
sample of sections (option a for both).

- Sampling: sections with at least 40 words of prose are grouped by area (`tutorial`, `advanced`,
  `deployment`, `how-to`, other pages); the 52 answerable questions are allocated to areas in
  proportion to their number of eligible sections and drawn with a fixed seed.
- Quotas: at least 20 paraphrased questions that avoid the section's wording; about 8 multi-fact
  questions whose answer needs a second section; 8 unanswerable questions, half of them near
  misses (the topic is in the corpus, the specific fact is not).
- Each answerable question gets a `reference_answer` of one to three sentences for stage 4.
- Alternatives are pooled from every retriever configuration, rerankers included.
- Questions are drafted in three batches of 20; the maintainer reviews each batch before the next.

## Consequences

- Reported numbers come from data never used for tuning.
- Results on v1 may be lower than on v0; that is expected and is the point.
- Writing from the text still leaks vocabulary; the paraphrase quota and a per-question `kind`
  tag let the results be split by question type.

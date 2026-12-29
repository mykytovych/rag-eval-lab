# ADR-018: Generator model

- Status: accepted
- Date: 2026-12-25

## Context

ADR-001 left the model open until candidates were measured on the development machine (GTX
1650 Ti with 4 GB, 16 GB RAM). Candidates must come from the official Ollama library and be small
enough to run mostly on that GPU.

`scripts/compare_generators.py` ran each candidate on the 17 dev questions (golden v0, 15
answerable) with the same retrieval: heading-384, hybrid, reranked, top 5. The test set was not
used, so the choice does not tune the reported numbers.

## Options

Measured with a 4096-token context. Seconds are per answer, retrieval included.

| Model | Median (max) s | Answered | Uncited | Citation precision | Fact coverage | Correct refusals |
|---|---|---|---|---|---|---|
| a. qwen3:4b, thinking | 109 (311) | 100% | 0% | 0.68 | 0.93 | 2 of 2 |
| b. granite4.2:3b, thinking | 55 (262) | 100% | 0% | 0.67 | 0.87 | 2 of 2 |
| c. granite4.2:3b, thinking off | 12 | 100% | 0% | 0.57 | 0.80 | 1 of 2 |
| d. phi4-mini:3.8b | 11 (19) | 73% | 36% | 0.64 | 0.47 | 2 of 2 |

From reading the answers:

- d refuses questions the docs do answer, and often cites nothing.
- c explained one routing question wrongly and once leaked a `</think>` tag into a correct
  refusal, which is why that refusal was not recognised.
- a and b are close: short, correct and cited. With 15 answerable questions, 0.93 against 0.87 is
  within noise.
- `qwen3:4b` with `think: false` writes its reasoning into the answer, so it was not compared.

## Decision

Option b, `granite4.2:3b` (Ollama ID `40577dc168a3`, Apache-2.0) with its default thinking, and a
6144-token context. Thinking shares the context with the prompt: at 4096 tokens it overflowed on
2 of 18 requests. At 6144 the three slowest questions were asked again; none overflowed and the
longest used 4244 tokens.

## Consequences

- Quality close to the best candidate in about half the time: roughly an hour for 60 questions.
- The model does not fit the GPU completely; at 6144 tokens about 19% of it runs on the CPU.
- Ollama tags can be moved to other weights; the ID above says which ones were measured.

## Update 2026-12-29: a limit on the reply

Three questions were too few to rule overflow out. In the first test run, stopped after 21
questions by an unrelated memory problem, 2 replies overflowed the 6144-token context. Ollama then
silently drops part of the prompt, excerpts included, and still returns an answer. Asked again
with the same settings, both questions fitted, so the length of the thinking varies from run to
run even at temperature 0:

| Question | Test run, 6144 | Again, 6144 | Again, 8192 |
|---|---|---|---|
| v1-001 | 8355 tokens, overflow | 3856 | 2192 |
| v1-007 | 5152 tokens, overflow | 2050 | 1218 |

These are test questions; only their token counts were used, not the quality of their answers.

| Option | Pros | Cons |
|---|---|---|
| a. Limit the reply to 4096 tokens; an unfinished reply is an error | An answer is never written without the excerpts; bounded time | Some questions get no answer |
| b. An 8192-token context | Fewer overflows | 8355 tokens would not fit either; more of the model runs on the CPU |
| c. Keep the answers and flag overflows | Nothing is lost | Some answers are written without the excerpts, also in `ask` |

Option a. Prompts are at most about 2000 tokens, so 4096 more fit the context. `ask` reports the
error; the evaluation counts the question as failed, which lowers the answered rate and the fact
coverage.

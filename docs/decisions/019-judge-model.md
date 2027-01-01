# ADR-019: Judge model

- Status: accepted
- Date: 2026-12-25

## Context

The judge (ADR-016) runs on the same machine as the generator, `granite4.2:3b` (ADR-018). Its
verdicts are checked against 30 manual labels (ADR-017), so the choice can be revised on evidence.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. qwen3:4b with thinking | A different model family, so it does not grade its own style; reasons before the verdict; already downloaded | Slow: about 100 s per answer, estimated from generation |
| b. granite4.2:3b, the generator itself | One model to run | Models tend to favour their own answers |
| c. An 8B model (qwen3:8b or granite4.2:8b) | Probably a better judge | About 5 GB more to download; does not fit the 4 GB GPU, so slower still; heavy for 16 GB RAM |

## Decision

Option a, `qwen3:4b` (Ollama ID `359d7dd4bcda`, Apache-2.0) with its default thinking.

## Consequences

- Judging about 52 answers takes an estimated hour and a half.
- Thinking cannot be switched off for this model: with `think: false` the reasoning moves into
  the reply.
- If agreement with the manual labels is poor, option c is the next step, checked on the same
  labels.

## Update 2026-12-29: a longer reply limit for the judge

With the limit of ADR-018 (4096 tokens) the judge did not finish on 11 of 49 answers, 5 of them
among the 30 labelled by hand. Three of the 11 were tried again with a limit of 6144 tokens: all
finished, after 4303 to 5854 tokens. Leaving the 11 out would drop the answers that the judge
finds hardest and could make its agreement with the labels look better than it is.

The judge now gets 6144 tokens for the reply in an 8192-token context; its prompts are at most
about 1500 tokens. Only the 11 unfinished answers were judged again: the other replies had ended
before the old limit. All 37 layers still fit the GPU, with about 0.25 GB free.

## Update 2027-01-01: agreement is poor

Cohen's kappa with the manual labels is 0.15 for correct and 0.44 for grounded.
[ADR-020](020-use-of-the-judge.md) decides what follows from that.

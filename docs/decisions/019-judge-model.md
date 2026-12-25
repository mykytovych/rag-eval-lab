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

# ADR-001: Local LLM via Ollama for generation and judging

- Status: accepted
- Date: 2026-12-15

## Context

The system needs an LLM in two places: to generate answers and to act as a judge for
generation metrics (faithfulness, answer relevance, citation correctness).

Constraints:

- The project budget is $0. Nothing may require paid API calls.
- Development hardware: Intel i5-10300H (4 cores), 16 GB RAM, NVIDIA GTX 1650 Ti with 4 GB VRAM.
- Results must be reproducible by anyone cloning the repository.
- CI must not need any API key.

The original brief asked for an Anthropic adapter. Without a budget it could never be run or
tested, so it would be dead code.

## Options

| Option | Pros | Cons |
|---|---|---|
| A. Local models via Ollama | Free forever; offline; private; model pinned by tag, so runs are reproducible | Slow on a 4 GB GPU; small models answer worse; a small judge is less reliable |
| B. Free tier of a hosted API | Stronger models; fast | Rate limits; terms can change at any time; prompts may be used for training; needs an account and a key; weaker reproducibility |
| C. A by default, B as an optional adapter | Flexible | Two integrations to build and maintain |

## Decision

Option A. Generation and judging run on local models served by Ollama. No Anthropic adapter is
written; the `LLM` interface stays provider-agnostic so an adapter can be added later.

The concrete model(s) are chosen in stage 4 in a separate ADR, after measuring speed and quality
on the development machine rather than picking from memory.

## Consequences

- Zero cost; every experiment can be re-run by anyone with the same hardware class.
- Absolute answer quality will be lower than with frontier models. The project's claim is about
  measuring quality honestly, not about maximising it.
- The judge is a small model, so its reliability is not assumed: it is measured against manual
  labels on 30 answers (agreement reported in the README).
- Full generation experiments are slow, so they run on a few configurations; wide sweeps are done
  on retrieval metrics, which need no LLM.
- "Cost" in reports is an estimate: real token counts times a configurable price table
  (zero for local models). Details in the stage 5 ADR.
- CI uses a deterministic `FakeLLM` and needs neither Ollama nor any key.

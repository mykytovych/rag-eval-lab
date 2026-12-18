# ADR-016: What the LLM judge decides

- Status: accepted
- Date: 2026-12-18

## Context

Answer quality cannot be measured by string matching. A local LLM judge (ADR-001) is small, so
its verdicts are only useful if they agree with a human; that agreement is measured on 30
manually labelled answers (ADR-017).

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Two binary verdicts: correct (agrees with the reference answer, nothing important missing or wrong) and grounded (every claim is supported by the cited chunks) | Easy for a human to label; agreement is measured with Cohen's kappa | Less nuance |
| b. A 1-5 scale per criterion | More resolution | Humans and small models agree poorly on scales; hard to validate on 30 examples |
| c. Split the answer into claims and check each one (as RAGAS does) | Most detailed | Many LLM calls per answer; a small model makes errors at every step |

## Decision

Option a. For each answer the judge returns two yes/no verdicts with a one-sentence reason.
Refusals are not judged: whether a refusal is right is decided by the question's kind, without an
LLM.

## Consequences

- Reported generation quality is the share of correct and of grounded answers, with bootstrap
  intervals (ADR-011).
- The judge model is chosen by measurement in a separate ADR; a judge from the same family as the
  generator may prefer its own style, which the human comparison would reveal.

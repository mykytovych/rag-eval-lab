# ADR-017: Validating the judge against manual labels

- Status: accepted
- Date: 2026-12-18

## Context

The judge's verdicts (ADR-016) are trusted only as far as they agree with a human. The labelling
budget is 30 answers.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. 30 answers sampled across question kinds; the maintainer labels them blind, without seeing the judge's verdicts | Labels are not anchored by the judge | Slower to label |
| b. The same 30, labelled while seeing the judge's verdicts | Faster | Anchoring: the human tends to agree with what is shown |
| c. Label all 60 answers | Tighter agreement estimate | Twice the labelling work |

## Decision

Option a. The 30 answers are drawn with a fixed seed, stratified by kind, unanswerable questions
included. The maintainer writes verdicts into a YAML file that holds only the question, the cited
chunks, the reference answer and the generated answer. The judge runs separately. Reported:
accuracy and Cohen's kappa per verdict, with bootstrap intervals, and every disagreement listed.

## Consequences

- The README reports how far the judge can be trusted, not just its scores.
- With 30 labels the kappa interval is wide; that is stated, not hidden.
- If agreement is poor, judge scores are reported as indicative only, or the judge prompt or model
  changes and is re-validated on the same labels.

## Update 2026-12-29: refusals are not in the sample

The judge does not grade refusals (ADR-016) or questions without an answer (ADR-018), so there is
no verdict to compare a label with. The 30 answers are drawn from the 49 that the judge grades, in
proportion to their kinds: 13 paraphrase, 11 lexical, 5 multi_fact and 1 near_miss. Unanswerable
questions therefore appear only where the model answered instead of refusing.

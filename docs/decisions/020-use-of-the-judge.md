# ADR-020: What the judge is used for after validation

- Status: accepted
- Date: 2027-01-01

## Context

The judge (ADR-019) was compared with 30 blind manual labels, as ADR-017 requires:

| | correct | grounded |
|---|---|---|
| Accuracy | 0.73 [0.57, 0.87] | 0.87 [0.73, 0.97] |
| Cohen's kappa | 0.15 [0.00, 0.44] | 0.44 [0.00, 0.87] |
| Manual "no" that the judge caught | 1 of 9 | 2 of 6 |
| Manual "yes" that the judge rejected | 0 | 0 |

The judge errs in one direction only: it accepts almost everything. On the same 30 answers it
reports 97% correct, the labels 70%. In one of the replies read, its reasoning noticed that the key
option of the reference was missing and still decided "yes". Accuracy hides this, because most
answers are correct anyway.

The one "no" that the judge got right is v1-u02. Labelling showed that its reference is wrong: it
says that the docs do not give the Argon2 parameters, but they appear in an example password hash.
Without this question the judge said "correct" to all 29 answers, and its kappa is 0.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Keep the judge as it is, call its scores indicative and report the manual labels as answer quality | Honest; no further runs | No automatic measure of correctness |
| b. One stricter prompt that checks the key points of the reference one by one, accepted only if kappa reaches 0.6 | Aims at the observed cause; same model | Tuned and tested on the same 30 labels, so the new agreement would look better than it is |
| c. An 8B judge | Probably more careful | About 5 GB more to download; does not fit the 4 GB GPU, so much slower |

## Decision

Option a. Answer quality is what the 30 manual labels say. The judge's scores are published only
next to its agreement with them.

## Consequences

- Nothing is decided by the judge: it does not choose between models or prompts, and it will not
  be part of the CI gate.
- Checks that need no LLM (answered, refusals, citation precision, fact coverage) can still be
  compared between runs. They do not show whether the text of an answer is right.
- After a change of the generator or its prompt, correctness has to be labelled by hand again.
- The 30 labels remain a test set for a future judge: options b and c are still open.

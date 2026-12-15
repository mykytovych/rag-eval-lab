# ADR-011: Confidence intervals for comparing configurations

- Status: accepted
- Date: 2026-12-15

## Context

With about 52 answerable questions, a difference of 0.05 in a mean metric can easily be noise.
A comparison table of bare means invites conclusions the data cannot support.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Means only | Simple | Hides uncertainty |
| b. Paired bootstrap: 95% interval for every metric and for the difference to a baseline | No distribution assumptions; pairing by question removes the noise of question difficulty; NumPy only | Wide intervals make the table look less decisive |
| c. Wilcoxon or permutation tests with p-values | Familiar from papers | Needs SciPy; many comparisons need a multiple-testing correction |

## Decision

Option b: percentile bootstrap with 10,000 resamples and a fixed seed. Every configuration is
resampled with the same question indices, so the interval of a difference is computed on the
per-question differences of the paired runs.

## Consequences

- Intervals of roughly plus or minus 0.1 are expected for MRR at this sample size; the README
  says so.
- A difference whose interval contains 0 is reported as "no evidence of a difference", not as a
  win.
- The percentile bootstrap is approximate for very small samples and for metrics that are mostly
  0 or 1; it is adequate for a comparison table, not for a publication.

# ADR-022: Cost estimate

- Status: accepted
- Date: 2027-01-02

## Context

Everything runs locally, so the real price of a request is zero. A cost per query is still useful:
it shows what the same traffic would cost in a hosted product.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Token counts times the list price of a hosted model | Comparable with real products; exact token counts | The price is hypothetical and needs a source and a date |
| b. Electricity | Closer to what is really spent | Rough; specific to one laptop and one tariff |
| c. Token counts only | No assumptions | No cost |

## Decision

Option a, with the price that IBM lists for `granite-4h-small` on
[watsonx.ai](https://www.ibm.com/watsonx/pricing), read on 2027-01-02: 0.0636 USD per million
input tokens and 0.265 USD per million output tokens. IBM lists no price for a 3B Granite 4 model,
so this is a larger model of the same family.

## Consequences

- The report calls it an estimate and says that the real cost is zero.
- The reasoning of the model is billed as output, as hosted models do it.
- A reply from the cache costs nothing; an unfinished reply costs its tokens.
- The price is two constants in `tracing.py`. Changing them affects new traces only.

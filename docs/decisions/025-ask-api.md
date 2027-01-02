# ADR-025: The `/ask` API

- Status: accepted
- Date: 2027-01-02

## Context

A request takes more than a minute, and 97% of that is the model (stage 5). Most of the tokens are
reasoning that the user never sees. The API is used locally by one person.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Plain request: wait and return JSON | Simple; easy to test | The client waits one to four minutes |
| b. Streamed answer | Text appears gradually | The first visible word still comes late, after the reasoning |
| c. Queue: return an id, fetch the result later | No long connection | Needs stored job state; too much for this project |

## Decision

Option a, with FastAPI: `POST /ask` takes a question and returns the answer, its sources, whether
it was refused, whether it came from the cache, and the time. It uses the best configuration of
stage 3, the answer cache (ADR-023) and the request traces (ADR-021).

## Consequences

- 503 means that Ollama cannot be used, 504 that the model did not finish in time or within its
  reply limit.
- New dependencies: `fastapi` and `uvicorn` (with `starlette` and `opentelemetry-api`, which
  FastAPI requires and which exports nothing by itself), and `httpx` for the tests.
- There is no authentication, so the server must stay on `127.0.0.1`. Requests whose `Host` is not
  local are refused, which stops a web page from reaching the API through DNS rebinding.
- The interactive page `/docs` loads its scripts from a public CDN when it is opened; `/ask` itself
  needs no internet.

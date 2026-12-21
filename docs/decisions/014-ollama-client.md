# ADR-014: How the code talks to Ollama

- Status: accepted
- Date: 2026-12-18

## Context

Generation and judging call a local Ollama server (ADR-001) running in Docker and published on
`127.0.0.1` only (ADR-002). The code needs one operation: send a system and a user message, get
the reply. Every dependency is a supply-chain risk that must be justified (ADR-002).

## Options

| Option | Pros | Cons |
|---|---|---|
| a. The official `ollama` Python package | Ready-made API | A new dependency with its own dependencies, for one call |
| b. `httpx` as a direct dependency | Convenient HTTP client | A new direct dependency for one POST request |
| c. The standard library (`urllib.request`) | No new dependency; Ollama's `/api/chat` is one JSON request | A little more code for timeouts and errors |

## Decision

Option c. `OllamaLLM` posts to `/api/chat` with `stream: false`, temperature 0 and a fixed seed.
The base URL must be `http://127.0.0.1` or `http://localhost`, so a misconfiguration cannot send
prompts to another host. Code depends on a small `LLM` protocol; tests use a `FakeLLM`.

## Consequences

- No new runtime dependency.
- CI never needs Ollama: everything above the client is tested with `FakeLLM`.
- Temperature 0 and a fixed seed make runs repeatable on the same machine, but not guaranteed
  identical across hardware or Ollama versions; the Ollama image is pinned by digest for that
  reason.

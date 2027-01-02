# ADR-026: What goes into the application image

- Status: accepted
- Date: 2027-01-02

## Context

The API needs code, Python packages, two ONNX models (226 MB) and an index built from the docs.

## Options

| Option | Pros | Cons |
|---|---|---|
| a. Only code and packages; `data/` is mounted from the host | Smaller image; uses the models and index that are already there | `ingest` has to run once first |
| b. Everything inside | Works at once | About 230 MB larger, slower to build, and it would redistribute the models |
| c. Download at the first start | Small image | The container needs internet; slow first start |

## Decision

Option a. Models and index are mounted read-only; only the cache and the traces are writable.

## Consequences

- The container runs as a non-root user without extra privileges, and its port is published on
  `127.0.0.1` only (ADR-002).
- The Ollama client accepts one more host besides the local ones: `ollama`, the name of the service
  in the compose network.
- The address of Ollama and the data directory become environment variables, documented in
  `.env.example`. There are still no secrets.

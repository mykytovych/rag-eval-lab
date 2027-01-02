# ADR-002: Security baseline and isolation level

- Status: accepted
- Date: 2026-12-15

## Context

The project downloads and runs third-party code and data on the developer's own PC: Python
packages, ML model weights, a local LLM server, Docker images and a documentation corpus.
Protecting that machine is the first non-functional requirement.

Threats that are realistic for this project:

1. Model weights in pickle format (`.bin`, `.pt`) can execute arbitrary code when loaded.
2. Malicious or typo-squatted packages on PyPI.
3. Installers fetched from unofficial sources or piped into a shell.
4. A local LLM server exposed to the network, or bugs in its model-file parser.
5. Executable code inside the downloaded corpus (FastAPI docs ship `.py` examples).
6. Prompt injection through corpus text.
7. Compromised or mutable GitHub Actions.
8. Untrusted Docker images.

## Options (isolation level)

| Option | Pros | Cons |
|---|---|---|
| a. Everything native on Windows, plus hygiene | Simplest, fastest | Ollama and ML packages run with full user permissions |
| b. Own code and tests native; third-party runtimes (Ollama, vector database) in Docker | The riskiest third-party binary, which parses model files from the internet, is isolated; nothing extra installed on Windows; removed with one command; docker-compose is needed in stage 6 anyway | GPU inside Docker Desktop goes through WSL2 and must be verified on the GTX 1650 Ti |
| c. Everything in a dev container | Maximum isolation | Much more friction day to day, harder GPU access for embeddings, slower tests; excessive for this project |

## Decision

Option b, plus the following baseline. Each rule maps to a threat above.

| Threat | Rule |
|---|---|
| 1 | Only `safetensors` weights from well-known publishers, pinned to a commit revision. `trust_remote_code` is never enabled. |
| 2 | Minimal dependencies, each justified when added. `uv.lock` pins versions and hashes; installs use `uv sync --locked`. `pip-audit` runs in CI; Dependabot proposes updates. |
| 3 | Tools are installed only from official sources (winget with installer hash verification, official GitHub releases). |
| 4 | Ollama runs in Docker, bound to `127.0.0.1` only, with models from the official library. |
| 5 | The corpus is data: it is read as text and never imported or executed. |
| 6 | The LLM gets no tools and its output is never executed. The worst case is a bad answer, which the evaluation catches. |
| 7 | Actions are pinned to full commit SHAs; the workflow has `contents: read` only, `persist-credentials: false`, and no secrets. |
| 8 | Official images only, pinned by digest; containers run as non-root; ports published on `127.0.0.1`. |

Also: ruff's `S` (bandit) rules lint our own code for insecure patterns; `.env` is ignored by git
and only `.env.example` is committed; antivirus stays on with no exclusions for this project.

## Consequences

- Most supply-chain risks are reduced to "a trusted publisher was compromised", which no project
  of this size can fully prevent.
- Some choices cost convenience: no `curl | sh` installers, no community models in pickle format,
  manual review of every new dependency.
- If GPU passthrough to Docker does not work, the fallback (CPU in Docker, or native Ollama) is a
  new decision recorded as a superseding ADR.
- `pip-audit` only knows published vulnerabilities; it is a tripwire, not a guarantee.

## Update 2027-01-02: telemetry of ONNX Runtime

The log of the API container showed that the official Linux build of ONNX Runtime 1.32 sends usage
events to Microsoft by default (its `Privacy.md` says so). Every run on Linux before this date,
CI included, had it switched on. The Windows wheel contains no uploader; it passes its events to
Windows.

`onnx_session.py` is now the only place that imports the library, and it switches both off. New
rule: when a dependency is added or updated, check whether it sends telemetry.

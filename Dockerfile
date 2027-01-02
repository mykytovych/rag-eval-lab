# The API (ADR-025, ADR-026): code and locked packages only. Models and the index are mounted by
# compose.yaml. Base images are official and pinned by digest (ADR-002).
FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
# Packages first, so that a change of our code does not install them again.
RUN uv sync --locked --no-dev --no-install-project
COPY src src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH DATA_DIR=/data HF_HUB_OFFLINE=1
USER 1000:1000
EXPOSE 8000
# 0.0.0.0 is inside the container; compose.yaml publishes the port on 127.0.0.1 only.
CMD ["uvicorn", "rag_eval_lab.api:create_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]

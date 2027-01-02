"""HTTP API: `POST /ask` (ADR-025).

Run locally: uv run uvicorn rag_eval_lab.api:create_app_from_env --factory
"""

import os
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag_eval_lab.cache import CachedLLM, SqliteCache
from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.generation import answer_question
from rag_eval_lab.index import load_index
from rag_eval_lab.llm import (
    DEFAULT_URL,
    GENERATOR_MODEL,
    LLM,
    LLMError,
    LLMTimeoutError,
    OllamaLLM,
    UnfinishedReplyError,
)
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever, ensure_reranker

INDEX = "heading-384"  # with hybrid search and the reranker: the best run of stage 3


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class Source(BaseModel):
    number: int  # as cited in the answer: [number]
    page: str
    anchor: str | None


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    cached: bool
    seconds: float


def create_app(retriever: Retriever, llm: LLM, trace_file: Path) -> FastAPI:
    app = FastAPI(title="rag-eval-lab")
    # Without this a web page could reach the API through DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Answer a question about FastAPI from its documentation, with sources."""
        started = time.perf_counter()
        try:
            generated = answer_question(request.question, retriever, llm, trace_file=trace_file)
        except (LLMTimeoutError, UnfinishedReplyError) as error:
            raise HTTPException(504, str(error)) from error
        except LLMError as error:
            raise HTTPException(503, str(error)) from error
        cited = [(n, generated.chunks[n - 1]) for n in generated.answer.citations]
        return AskResponse(
            answer=generated.answer.text.strip(),
            refused=generated.answer.refused,
            sources=[
                Source(number=n, page=c.doc_id, anchor=c.anchors[0] if c.anchors else None)
                for n, c in cited
            ],
            cached=generated.cached,
            seconds=round(time.perf_counter() - started, 2),
        )

    return app


def create_app_from_env() -> FastAPI:
    """The app with the real models; see .env.example for the variables."""
    data = Path(os.environ.get("DATA_DIR", "data"))
    index = load_index(data / "index" / INDEX)
    if index is None:
        raise RuntimeError(f"no index {INDEX} in {data}; run `rag-eval-lab ingest` first")
    embedder = OnnxEmbedder(ensure_model(data / "models" / "bge-small-en-v1.5"))
    reranker = CrossEncoderReranker(ensure_reranker(data / "models" / "ms-marco-MiniLM-L6-v2"))
    hybrid = build_retriever(RetrieverName.HYBRID, index, embedder, BGE_QUERY_INSTRUCTION)
    llm = OllamaLLM(GENERATOR_MODEL, os.environ.get("OLLAMA_URL", DEFAULT_URL))
    return create_app(
        RerankingRetriever(hybrid, reranker),
        CachedLLM(llm, SqliteCache(data / "cache" / "answers.sqlite")),
        data / "traces" / "ask.jsonl",
    )

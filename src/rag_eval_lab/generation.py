"""Answers from retrieved chunks, with numbered citations (ADR-015)."""

import re
from dataclasses import dataclass
from pathlib import Path

from rag_eval_lab.llm import LLM, UnfinishedReplyError
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.tracing import Trace, append_trace, record_stages, stage

TOP_K = 5  # chunks given to the model
REFUSAL = "The FastAPI documentation does not answer this question."

SYSTEM_PROMPT = f"""\
You answer questions about FastAPI using only the numbered documentation excerpts in the user \
message.

Rules:
- Use only facts stated in the excerpts. Do not add outside knowledge.
- After each sentence, cite the excerpts that support it by number in square brackets, for \
example [2] or [1][3].
- Be concise: answer in at most four sentences.
- If the excerpts do not contain the answer, reply with exactly this sentence and nothing else: \
{REFUSAL}"""

# "[2]", "[1][3]" and "[1, 3]" are all accepted; the numbers are what matter.
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    excerpts = "\n\n".join(f"[{n}] ({c.doc_id})\n{c.text}" for n, c in enumerate(chunks, 1))
    return f"Documentation excerpts:\n\n{excerpts}\n\nQuestion: {question}"


@dataclass(frozen=True)
class Answer:
    text: str
    refused: bool
    citations: tuple[int, ...]  # valid excerpt numbers, in order of first use
    invalid_citations: tuple[int, ...]  # numbers that point to no excerpt


def _is_refusal(text: str) -> bool:
    """The refusal sentence, ignoring case, surrounding quotes and the final period."""

    def bare(s: str) -> str:
        return " ".join(s.split()).strip("\"'").rstrip(".").lower()

    return bare(text) == bare(REFUSAL)


def parse_answer(text: str, n_chunks: int) -> Answer:
    if _is_refusal(text):
        return Answer(text=text, refused=True, citations=(), invalid_citations=())
    numbers = [int(n) for group in _CITATION.findall(text) for n in group.split(",")]
    unique = list(dict.fromkeys(numbers))
    return Answer(
        text=text,
        refused=False,
        citations=tuple(n for n in unique if 1 <= n <= n_chunks),
        invalid_citations=tuple(n for n in unique if not 1 <= n <= n_chunks),
    )


@dataclass(frozen=True)
class GeneratedAnswer:
    question: str
    chunks: tuple[Chunk, ...]  # the excerpts in prompt order: citation n is chunks[n - 1]
    answer: Answer
    cached: bool = False


def answer_question(
    question: str,
    retriever: Retriever,
    llm: LLM,
    k: int = TOP_K,
    trace_file: Path | None = None,
) -> GeneratedAnswer:
    """Answer from the top `k` chunks. With `trace_file`, failed requests are traced too."""
    trace = Trace(question=question, model=llm.model_id, system=SYSTEM_PROMPT)
    try:
        with record_stages(trace.seconds), stage("total"):
            with stage("retrieve"):
                scored = retriever.retrieve(question, k)
            trace.chunks = [{"id": s.chunk.chunk_id, "score": s.score} for s in scored]
            chunks = [s.chunk for s in scored]
            trace.prompt = build_prompt(question, chunks)
            with stage("generate"):
                reply = llm.complete(SYSTEM_PROMPT, trace.prompt)
        trace.answer = reply.text
        trace.cached = reply.cached
        trace.prompt_tokens = reply.prompt_tokens
        trace.completion_tokens = reply.completion_tokens
        answer = parse_answer(reply.text, len(chunks))
        return GeneratedAnswer(question, tuple(chunks), answer, reply.cached)
    except Exception as error:
        trace.error = str(error)
        if isinstance(error, UnfinishedReplyError):
            trace.prompt_tokens = error.prompt_tokens
            trace.completion_tokens = error.completion_tokens
        raise
    finally:
        if trace_file is not None:
            append_trace(trace_file, trace)

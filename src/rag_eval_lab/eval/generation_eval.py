"""Answer every golden question and check each answer without an LLM."""

import time
from collections.abc import Sequence
from dataclasses import dataclass

from rag_eval_lab.eval.generation_metrics import AnswerChecks, check_answer
from rag_eval_lab.eval.golden import GoldenItem
from rag_eval_lab.generation import TOP_K, Answer, GeneratedAnswer, answer_question
from rag_eval_lab.llm import LLM, UnfinishedReplyError
from rag_eval_lab.retrieval import Retriever


@dataclass(frozen=True)
class GenerationResult:
    item: GoldenItem
    generated: GeneratedAnswer
    checks: AnswerChecks
    seconds: float  # retrieval plus generation


def evaluate_generation(
    retriever: Retriever, llm: LLM, items: Sequence[GoldenItem], k: int = TOP_K
) -> list[GenerationResult]:
    """An unfinished reply is kept as an empty answer, which counts as a failure."""
    results = []
    for item in items:
        started = time.perf_counter()
        try:
            generated = answer_question(item.question, retriever, llm, k)
        except UnfinishedReplyError:
            nothing = Answer(text="", refused=False, citations=(), invalid_citations=())
            generated = GeneratedAnswer(item.question, (), nothing)
        seconds = time.perf_counter() - started
        results.append(GenerationResult(item, generated, check_answer(item, generated), seconds))
    return results

from fakes import FakeLLM

from rag_eval_lab.generation import (
    REFUSAL,
    SYSTEM_PROMPT,
    answer_question,
    build_prompt,
    parse_answer,
)
from rag_eval_lab.models import Chunk, ScoredChunk


def chunk(n: int) -> Chunk:
    return Chunk(chunk_id=f"p.md:{n}", doc_id="p.md", anchors=(), text=f"text {n}")


def test_prompt_numbers_the_excerpts_from_one_and_ends_with_the_question() -> None:
    prompt = build_prompt("How?", [chunk(7), chunk(8)])
    assert prompt == (
        "Documentation excerpts:\n\n[1] (p.md)\ntext 7\n\n[2] (p.md)\ntext 8\n\nQuestion: How?"
    )


def test_citations_are_deduplicated_in_order_and_out_of_range_ones_are_invalid() -> None:
    answer = parse_answer("Use Depends [2][1]. It caches [2, 3]. See [0] and [9].", n_chunks=3)
    assert answer.citations == (2, 1, 3)
    assert answer.invalid_citations == (0, 9)
    assert not answer.refused


def test_an_answer_without_markers_has_no_citations() -> None:
    answer = parse_answer("Use Depends.", n_chunks=3)
    assert answer.citations == () and answer.invalid_citations == ()


def test_the_refusal_is_recognised_despite_case_quotes_and_period() -> None:
    assert parse_answer(f'  "{REFUSAL.upper().rstrip(".")}"\n', n_chunks=5).refused


def test_a_hedged_answer_is_not_a_refusal() -> None:
    assert not parse_answer(f"{REFUSAL} But maybe use Depends [1].", n_chunks=5).refused


class TwoChunks:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=chunk(n), score=1.0) for n in (4, 5)][:k]


def test_answer_question_sends_the_prompt_and_parses_the_reply() -> None:
    llm = FakeLLM(lambda system, user: "Yes [2].")

    result = answer_question("Can I?", TwoChunks(), llm, k=5)

    assert llm.calls == [(SYSTEM_PROMPT, build_prompt("Can I?", [chunk(4), chunk(5)]))]
    assert result.chunks == (chunk(4), chunk(5))
    assert result.answer.citations == (2,)

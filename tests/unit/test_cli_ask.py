from rag_eval_lab.cli import format_answer
from rag_eval_lab.generation import REFUSAL, GeneratedAnswer, parse_answer
from rag_eval_lab.models import Chunk

CHUNKS = (
    Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=("first", "second"), text="a"),
    Chunk(chunk_id="b.md:0", doc_id="b.md", anchors=(), text="b"),
)


def generated(text: str) -> GeneratedAnswer:
    return GeneratedAnswer("q", CHUNKS, parse_answer(text, len(CHUNKS)))


def test_only_cited_excerpts_are_listed_as_sources() -> None:
    assert format_answer(generated("Use it [1].\n")) == "Use it [1].\n\nSources:\n[1] a.md#first"


def test_a_chunk_without_anchors_is_listed_by_page() -> None:
    assert format_answer(generated("Yes [2].")).endswith("Sources:\n[2] b.md")


def test_a_refusal_has_no_sources() -> None:
    assert format_answer(generated(REFUSAL)) == REFUSAL

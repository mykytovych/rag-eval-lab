import pytest

from rag_eval_lab.eval.generation_metrics import AnswerChecks, check_answer, summarize_checks
from rag_eval_lab.eval.golden import Fact, GoldenItem, Location
from rag_eval_lab.generation import REFUSAL, GeneratedAnswer, parse_answer
from rag_eval_lab.models import Chunk

CHUNKS = (
    Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=(), text="Use **Depends** to declare it."),
    Chunk(chunk_id="b.md:0", doc_id="b.md", anchors=(), text="Set use_cache=False to call again."),
    Chunk(chunk_id="c.md:0", doc_id="c.md", anchors=(), text="Unrelated text."),
)

TWO_FACTS = GoldenItem(
    id="q",
    question="How do I declare a dependency and call it every time?",
    evidence=(
        Fact(alternatives=(Location(doc_id="a.md", anchor="x", quote="Use Depends"),)),
        Fact(alternatives=(Location(doc_id="b.md", anchor="y", quote="use_cache=False"),)),
    ),
)
NO_ANSWER = GoldenItem(id="u", question="HTTP/3?", reference_answer="Not covered.")


def generated(text: str) -> GeneratedAnswer:
    return GeneratedAnswer("q", CHUNKS, parse_answer(text, len(CHUNKS)))


def test_citing_one_fact_and_an_unrelated_excerpt() -> None:
    # Cited: excerpt 1 (holds fact 1) and 3 (holds nothing); [7] points to no excerpt.
    checks = check_answer(TWO_FACTS, generated("Use Depends [1][3]. See [7]."))
    assert checks.cited and not checks.refused
    assert checks.invalid_citations == 1
    assert checks.citation_precision == pytest.approx(1 / 2)
    assert checks.fact_coverage == pytest.approx(1 / 2)


def test_citing_both_facts() -> None:
    checks = check_answer(TWO_FACTS, generated("Use Depends [1] with use_cache=False [2]."))
    assert checks.citation_precision == 1.0
    assert checks.fact_coverage == 1.0


def test_a_refused_answerable_question_covers_nothing() -> None:
    checks = check_answer(TWO_FACTS, generated(REFUSAL))
    assert checks.refused and not checks.cited
    assert checks.citation_precision is None
    assert checks.fact_coverage == 0.0


def test_an_unanswerable_question_has_no_citation_scores() -> None:
    checks = check_answer(NO_ANSWER, generated("Use Hypercorn [1]."))
    assert not checks.refused
    assert checks.citation_precision is None and checks.fact_coverage is None


def c(
    answerable: bool,
    refused: bool,
    cited: bool = True,
    invalid: int = 0,
    precision: float | None = None,
    coverage: float | None = None,
    failed: bool = False,
) -> AnswerChecks:
    return AnswerChecks("x", answerable, refused, failed, cited, invalid, precision, coverage)


def test_summary_rates_by_hand() -> None:
    checks = [
        c(True, False, precision=1.0, coverage=1.0),
        c(True, False, invalid=2, precision=0.5, coverage=0.5),
        c(True, False, cited=False, coverage=0.0),
        c(True, True, cited=False, coverage=0.0),
        c(True, False, cited=False, coverage=0.0, failed=True),
        c(False, True, cited=False),
        c(False, False),
        c(False, False, cited=False, failed=True),
    ]
    assert summarize_checks(checks) == {
        "answered": 3 / 5,  # of five answerable questions one was refused and one failed
        "failed": 2 / 8,
        "uncited": 1 / 3,  # of the three answers, one cites nothing
        "invalid_citations": 1 / 3,
        "citation_precision": 0.75,  # (1.0 + 0.5) / 2; the uncited answer has none
        "fact_coverage": 1.5 / 5,  # (1 + 0.5 + 0 + 0 + 0) / 5
        "correct_refusals": 1 / 3,  # a failure is not a refusal
    }


def test_rates_of_an_empty_group_are_none() -> None:
    summary = summarize_checks([c(True, False, precision=1.0, coverage=1.0)])
    assert summary["correct_refusals"] is None

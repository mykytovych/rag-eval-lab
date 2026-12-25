import pytest
from fakes import FakeLLM

from rag_eval_lab.eval.golden import GoldenItem
from rag_eval_lab.eval.judge import (
    JUDGE_PROMPT,
    Verdict,
    build_judge_prompt,
    judge_answer,
    parse_verdict,
)
from rag_eval_lab.generation import REFUSAL, GeneratedAnswer, parse_answer
from rag_eval_lab.models import Chunk

ITEM = GoldenItem(id="q", question="How?", reference_answer="Use Depends.")
CHUNKS = (
    Chunk(chunk_id="a.md:0", doc_id="a.md", anchors=(), text="alpha text"),
    Chunk(chunk_id="b.md:0", doc_id="b.md", anchors=(), text="beta text"),
)


def generated(text: str) -> GeneratedAnswer:
    return GeneratedAnswer("How?", CHUNKS, parse_answer(text, len(CHUNKS)))


def test_the_judge_sees_only_the_cited_excerpts() -> None:
    prompt = build_judge_prompt(ITEM, generated("With Depends [2]."))
    assert "[2] beta text" in prompt and "alpha text" not in prompt
    assert "Use Depends." in prompt and "With Depends [2]." in prompt


def test_an_answer_without_citations_is_marked_as_such() -> None:
    assert "(nothing is cited)" in build_judge_prompt(ITEM, generated("With Depends."))


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            "CORRECT: yes\nGROUNDED: no\nREASON: It adds a claim.",
            Verdict(True, False, "It adds a claim."),
        ),
        ("**CORRECT:** No\n**GROUNDED:** Yes", Verdict(False, True, "")),
        ("CORRECT: yes", None),
        ("CORRECT: yes or no\nGROUNDED: yes or no\nREASON: one sentence", None),
        ("CORRECT: yes\nGROUNDED: maybe", None),
        ("The answer looks fine.", None),
    ],
)
def test_parse_verdict(reply: str, expected: Verdict | None) -> None:
    assert parse_verdict(reply) == expected


def test_judge_answer_sends_the_judge_prompt() -> None:
    llm = FakeLLM(lambda system, user: "CORRECT: yes\nGROUNDED: yes\nREASON: Fine.")
    answer = generated("With Depends [1].")
    assert judge_answer(llm, ITEM, answer) == Verdict(True, True, "Fine.")
    assert llm.calls == [(JUDGE_PROMPT, build_judge_prompt(ITEM, answer))]


def test_refusals_are_not_judged() -> None:
    with pytest.raises(ValueError, match="refusals"):
        judge_answer(FakeLLM(lambda s, u: ""), ITEM, generated(REFUSAL))


def test_a_question_without_a_reference_cannot_be_judged() -> None:
    item = GoldenItem(id="q", question="How?")
    with pytest.raises(ValueError, match="reference"):
        build_judge_prompt(item, generated("With Depends [1]."))

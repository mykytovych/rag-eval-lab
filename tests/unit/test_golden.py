from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval_lab.eval.golden import (
    Fact,
    GoldenItem,
    GoldenSet,
    Location,
    load_golden,
    validate_golden,
)

PAGES = {
    "tutorial/body.md": (
        "# Request Body { #request-body }\n\nIntro text.\n\n"
        "## Import BaseModel { #import-basemodel }\n\nFirst, you need to import\n`BaseModel`.\n"
    )
}


def golden(*alternatives: Location, item_id: str = "q1") -> GoldenSet:
    item = GoldenItem(id=item_id, question="?", evidence=(Fact(alternatives=alternatives),))
    return GoldenSet(version="test", items=(item,))


def test_valid_label_has_no_problems_even_across_line_breaks() -> None:
    label = Location(
        doc_id="tutorial/body.md", anchor="import-basemodel", quote="you need to import `BaseModel`"
    )
    assert validate_golden(golden(label), PAGES) == []


def test_quote_may_omit_markdown_marks() -> None:
    label = Location(doc_id="tutorial/body.md", anchor="import-basemodel", quote="import BaseModel")
    assert validate_golden(golden(label), PAGES) == []


@pytest.mark.parametrize(
    ("evidence", "problem"),
    [
        (Location(doc_id="missing.md", anchor="x", quote="x"), "page not in corpus"),
        (Location(doc_id="tutorial/body.md", anchor="nope", quote="x"), "anchor not on page"),
        (
            Location(doc_id="tutorial/body.md", anchor="request-body", quote="import `BaseModel`"),
            "quote not found in section",  # the quote is on the page, but in another section
        ),
        (
            Location(doc_id="tutorial/body.md", anchor="request-body", quote="w " * 21),
            "quote longer than 20 words",
        ),
    ],
)
def test_invalid_labels_are_reported(evidence: Location, problem: str) -> None:
    problems = validate_golden(golden(evidence), PAGES)
    assert any(problem in p for p in problems), problems


def test_duplicate_ids_are_reported() -> None:
    item = GoldenItem(id="q1", question="?")
    assert validate_golden(GoldenSet(version="t", items=(item, item)), PAGES) == ["duplicate id q1"]


def test_load_golden_reads_yaml_and_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(
        "version: v0\nitems:\n  - id: q1\n    question: Why?\n"
        "  - id: q2\n    question: How?\n    evidence:\n"
        "      - alternatives:\n"
        "          - {doc_id: a.md, anchor: a, quote: text}\n",
        encoding="utf-8",
    )
    loaded = load_golden(path)
    assert [item.answerable for item in loaded.items] == [False, True]

    path.write_text("version: v0\nitems: []\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_golden(path)


def test_a_fact_needs_at_least_one_location() -> None:
    with pytest.raises(ValidationError):
        Fact(alternatives=())


def test_every_alternative_location_is_validated() -> None:
    good = Location(doc_id="tutorial/body.md", anchor="request-body", quote="Intro text.")
    bad = Location(doc_id="tutorial/body.md", anchor="request-body", quote="not there")
    problems = validate_golden(golden(good, bad), PAGES)
    assert problems == ["q1 (tutorial/body.md#request-body): quote not found in section"]


FACT = Fact(alternatives=(Location(doc_id="a.md", anchor="a", quote="x"),))


@pytest.mark.parametrize(
    ("kind", "evidence"),
    [
        ("unanswerable", (FACT,)),  # an unanswerable question cannot have evidence
        ("near_miss", (FACT,)),
        ("paraphrase", ()),  # an answerable kind needs evidence
        ("multi_fact", (FACT,)),  # needs at least two facts
    ],
)
def test_kind_must_match_the_evidence(kind: str, evidence: tuple[Fact, ...]) -> None:
    with pytest.raises(ValidationError, match="q1"):
        GoldenItem.model_validate({"id": "q1", "question": "?", "kind": kind, "evidence": evidence})


def test_kinds_that_match_their_evidence_are_accepted() -> None:
    GoldenItem(id="q1", question="?", kind="multi_fact", evidence=(FACT, FACT))
    GoldenItem(id="q2", question="?", kind="near_miss")

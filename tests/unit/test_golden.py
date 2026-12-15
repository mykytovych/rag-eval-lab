from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval_lab.eval.golden import Evidence, GoldenItem, GoldenSet, load_golden, validate_golden

PAGES = {
    "tutorial/body.md": (
        "# Request Body { #request-body }\n\nIntro text.\n\n"
        "## Import BaseModel { #import-basemodel }\n\nFirst, you need to import\n`BaseModel`.\n"
    )
}


def golden(*evidence: Evidence, item_id: str = "q1") -> GoldenSet:
    return GoldenSet(
        version="test", items=(GoldenItem(id=item_id, question="?", evidence=evidence),)
    )


def test_valid_label_has_no_problems_even_across_line_breaks() -> None:
    label = Evidence(
        doc_id="tutorial/body.md", anchor="import-basemodel", quote="you need to import `BaseModel`"
    )
    assert validate_golden(golden(label), PAGES) == []


def test_quote_may_omit_markdown_marks() -> None:
    label = Evidence(doc_id="tutorial/body.md", anchor="import-basemodel", quote="import BaseModel")
    assert validate_golden(golden(label), PAGES) == []


@pytest.mark.parametrize(
    ("evidence", "problem"),
    [
        (Evidence(doc_id="missing.md", anchor="x", quote="x"), "page not in corpus"),
        (Evidence(doc_id="tutorial/body.md", anchor="nope", quote="x"), "anchor not on page"),
        (
            Evidence(doc_id="tutorial/body.md", anchor="request-body", quote="import `BaseModel`"),
            "quote not found in section",  # the quote is on the page, but in another section
        ),
        (
            Evidence(doc_id="tutorial/body.md", anchor="request-body", quote="w " * 21),
            "quote longer than 20 words",
        ),
    ],
)
def test_invalid_labels_are_reported(evidence: Evidence, problem: str) -> None:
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
        "      - {doc_id: a.md, anchor: a, quote: text}\n",
        encoding="utf-8",
    )
    loaded = load_golden(path)
    assert [item.answerable for item in loaded.items] == [False, True]

    path.write_text("version: v0\nitems: []\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_golden(path)

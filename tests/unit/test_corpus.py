from pathlib import Path

import pytest

from rag_eval_lab.ingest.corpus import DOCS_DIR, is_included, list_pages


@pytest.mark.parametrize(
    ("doc_id", "expected"),
    [
        ("tutorial/body.md", True),
        ("async.md", True),
        ("release-notes.md", False),
        ("fastapi-people.md", False),
        ("reference/fastapi.md", False),
        ("tutorial/reference.md", True),  # only the top-level reference/ folder is excluded
        ("img/logo.png", False),
    ],
)
def test_is_included(doc_id: str, expected: bool) -> None:
    assert is_included(doc_id) is expected


def test_list_pages_returns_sorted_posix_ids(tmp_path: Path) -> None:
    docs = tmp_path / DOCS_DIR
    for doc_id in ("tutorial/z.md", "a.md", "release-notes.md", "reference/x.md"):
        (docs / doc_id).parent.mkdir(parents=True, exist_ok=True)
        (docs / doc_id).write_text("# x\n", encoding="utf-8")
    assert list_pages(tmp_path) == ["a.md", "tutorial/z.md"]

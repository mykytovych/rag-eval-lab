import re

import pytest
from pydantic import ValidationError

from rag_eval_lab.ingest.chunking import (
    ChunkingConfig,
    ChunkText,
    Section,
    Strategy,
    TokenSpans,
    chunk_by_headings,
    chunk_fixed,
    chunk_page,
    parse_sections,
)

PAGE = """# Title { #title }

Intro.

## A { #a }

Text A.

```python
# not a heading
```

### A1 { #a1 }

Deep.

#### Detail { #detail }

More.

## B { #b }
"""


def test_parse_sections_splits_at_h1_to_h3_and_ignores_code() -> None:
    assert parse_sections(PAGE) == [
        Section(("Title",), "title", "# Title", "Intro."),
        Section(("Title", "A"), "a", "## A", "Text A.\n\n```python\n# not a heading\n```"),
        Section(("Title", "A", "A1"), "a1", "### A1", "Deep.\n\n#### Detail\n\nMore."),
        Section(("Title", "B"), "b", "## B", ""),
    ]


def test_heading_without_explicit_anchor_gets_a_slug() -> None:
    sections = parse_sections("## LLM Prompt per Language\n\nText.")
    assert sections[0].anchor == "llm-prompt-per-language"


def test_fixed_windows_share_overlap_tokens(word_spans: TokenSpans) -> None:
    sections = parse_sections("w0 w1 w2 w3 w4 w5 w6 w7 w8 w9")
    # size 4, overlap 1 -> step 3: tokens [0:4], [3:7], [6:10]
    assert chunk_fixed(sections, word_spans, max_tokens=4, overlap=1) == [
        ChunkText("w0 w1 w2 w3", ()),
        ChunkText("w3 w4 w5 w6", ()),
        ChunkText("w6 w7 w8 w9", ()),
    ]


def _piece_spans(text: str) -> list[tuple[int, int]]:
    """A tokenizer whose pieces depend on where a word starts: 2 characters, then 3 at a time.

    "abcde" is "ab" + "cde", but "cde" on its own is "cd" + "e": one token more.
    """
    spans = []
    for match in re.finditer(r"\S+", text):
        start, end = match.span()
        spans.append((start, min(start + 2, end)))
        spans += [(i, min(i + 3, end)) for i in range(start + 2, end, 3)]
    return spans


def test_fixed_windows_that_start_inside_a_word_are_trimmed_to_fit() -> None:
    sections = parse_sections("abcde abcde")
    # Tokens: ab, cde, ab, cde. Size 2, overlap 1 gives windows [0:2], [1:3], [2:4].
    # [1:3] is "cde ab", which re-tokenises into cd, e, ab (3 tokens): trimmed to "cde".
    chunks = chunk_fixed(sections, _piece_spans, max_tokens=2, overlap=1)
    assert [c.text for c in chunks] == ["abcde", "cde", "abcde"]
    assert all(len(_piece_spans(c.text)) <= 2 for c in chunks)


def test_fixed_window_records_every_section_it_touches(word_spans: TokenSpans) -> None:
    sections = parse_sections("# T { #t }\n\nalpha beta\n\n## S { #s }\n\ngamma delta")
    # Page text without anchors: "# T", "alpha beta", "## S", "gamma delta" = 8 tokens.
    assert chunk_fixed(sections, word_spans, max_tokens=5, overlap=0) == [
        ChunkText("# T\n\nalpha beta\n\n##", ("t", "s")),
        ChunkText("S\n\ngamma delta", ("s",)),
    ]


def test_heading_chunks_start_with_breadcrumb_and_respect_budget(
    word_spans: TokenSpans,
) -> None:
    # Budgets with max_tokens=9: "Title" 9-1=8, "Title > A" 9-3=6, "Title > A > A1" 9-5=4.
    # Section A: "Text A." (2) + code block (6) = 8 > 6, so they become two chunks.
    # Section A1: "Deep." (1) + "#### Detail" (2) + "More." (1) = 4, so one chunk.
    chunks = chunk_by_headings(parse_sections(PAGE), word_spans, max_tokens=9)
    assert chunks == [
        ChunkText("Title\n\nIntro.", ("title",)),
        ChunkText("Title > A\n\nText A.", ("a",)),
        ChunkText("Title > A\n\n```python\n# not a heading\n```", ("a",)),
        ChunkText("Title > A > A1\n\nDeep.\n\n#### Detail\n\nMore.", ("a1",)),
    ]  # section B has no body and yields no chunk
    assert all(len(word_spans(chunk.text)) <= 9 for chunk in chunks)


def test_heading_keeps_a_code_block_whole_when_it_fits(word_spans: TokenSpans) -> None:
    sections = [Section(("T",), None, "# T", "Intro words\n\n```python\nx = 1\n\ny = 2\n```")]
    # The code block is 8 tokens; with the 1-token breadcrumb the budget is exactly 8.
    assert chunk_by_headings(sections, word_spans, max_tokens=9) == [
        ChunkText("T\n\nIntro words", ()),
        ChunkText("T\n\n```python\nx = 1\n\ny = 2\n```", ()),
    ]


def test_heading_splits_a_long_block_by_lines(word_spans: TokenSpans) -> None:
    sections = [Section(("T",), None, "# T", "l1 a\nl2 b\nl3 c")]
    assert chunk_by_headings(sections, word_spans, max_tokens=5) == [
        ChunkText("T\n\nl1 a\nl2 b", ()),
        ChunkText("T\n\nl3 c", ()),
    ]


def test_heading_splits_a_long_line_by_tokens(word_spans: TokenSpans) -> None:
    sections = [Section(("T",), None, "# T", "a b c d e f g")]
    assert [c.text for c in chunk_by_headings(sections, word_spans, max_tokens=4)] == [
        "T\n\na b c",
        "T\n\nd e f",
        "T\n\ng",
    ]


def test_chunk_page_dispatches_on_strategy(word_spans: TokenSpans) -> None:
    fixed = ChunkingConfig(strategy=Strategy.FIXED, max_tokens=100, overlap=10)
    heading = ChunkingConfig(strategy=Strategy.HEADING, max_tokens=100)
    assert len(chunk_page(PAGE, fixed, word_spans)) == 1
    assert len(chunk_page(PAGE, heading, word_spans)) == 3


def test_config_names() -> None:
    assert ChunkingConfig(strategy=Strategy.FIXED, max_tokens=256, overlap=32).name == (
        "fixed-256-32"
    )
    assert ChunkingConfig(strategy=Strategy.HEADING, max_tokens=384).name == "heading-384"


@pytest.mark.parametrize(
    ("strategy", "max_tokens", "overlap"),
    [(Strategy.FIXED, 10, 10), (Strategy.HEADING, 10, 2), (Strategy.FIXED, 0, 0)],
)
def test_config_rejects_invalid_values(strategy: Strategy, max_tokens: int, overlap: int) -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(strategy=strategy, max_tokens=max_tokens, overlap=overlap)

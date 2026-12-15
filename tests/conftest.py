import re

import pytest

from rag_eval_lab.ingest.chunking import TokenSpans


def _word_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


@pytest.fixture
def word_spans() -> TokenSpans:
    """A stand-in tokenizer: every whitespace-separated word is one token."""
    return _word_spans

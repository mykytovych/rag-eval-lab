import pytest
from fakes import word_spans as _word_spans

from rag_eval_lab.ingest.chunking import TokenSpans


@pytest.fixture
def word_spans() -> TokenSpans:
    """A stand-in tokenizer: every whitespace-separated word is one token."""
    return _word_spans

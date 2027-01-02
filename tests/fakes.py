"""Deterministic stand-ins for the tokenizer, the embedder and the LLM."""

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from rag_eval_lab.embeddings import Vectors
from rag_eval_lab.llm import Reply


def word_spans(text: str) -> list[tuple[int, int]]:
    """Every whitespace-separated word is one token."""
    return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


class FakeEmbedder:
    """8-dimensional vectors derived from a hash of the text; records what it embedded."""

    max_tokens = 50

    def __init__(self, model_id: str = "fake") -> None:
        self.model_id = model_id
        self.embedded: list[str] = []

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return word_spans(text)

    def embed(self, texts: Sequence[str]) -> Vectors:
        self.embedded.extend(texts)
        rows = [np.frombuffer(hashlib.sha256(t.encode()).digest()[:8], np.uint8) for t in texts]
        return np.array(rows, dtype=np.float32).reshape(len(texts), 8)


class FakeLLM:
    """Returns replies from a function of the messages; counts words as tokens."""

    def __init__(self, reply: Callable[[str, str], str], model_id: str = "fake-llm") -> None:
        self.model_id = model_id
        self.settings: Mapping[str, object] = {}
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Reply:
        self.calls.append((system, user))
        text = self._reply(system, user)
        return Reply(text, len(f"{system} {user}".split()), len(text.split()))

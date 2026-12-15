"""Golden dataset: questions with evidence quotes, validated against the corpus (ADR-007)."""

from collections import Counter
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from rag_eval_lab.ingest.chunking import parse_sections

MAX_QUOTE_WORDS = 20


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    anchor: str
    quote: str


class GoldenItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    evidence: tuple[Evidence, ...] = ()  # empty: the corpus does not answer the question

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


class GoldenSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    items: tuple[GoldenItem, ...]


def normalize(text: str) -> str:
    """Drop markdown emphasis and code marks and collapse whitespace before matching quotes.

    Applied to quotes and chunk texts alike, so a quote can be written as plain prose.
    """
    return " ".join(text.replace("*", "").replace("`", "").split())


def load_golden(path: Path) -> GoldenSet:
    return GoldenSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def validate_golden(golden: GoldenSet, pages: dict[str, str]) -> list[str]:
    """Return every problem found; an empty list means the labels match the corpus."""
    problems = [
        f"duplicate id {item_id}"
        for item_id, count in Counter(item.id for item in golden.items).items()
        if count > 1
    ]
    for item in golden.items:
        for evidence in item.evidence:
            where = f"{item.id} ({evidence.doc_id}#{evidence.anchor})"
            if len(evidence.quote.split()) > MAX_QUOTE_WORDS:
                problems.append(f"{where}: quote longer than {MAX_QUOTE_WORDS} words")
            if evidence.doc_id not in pages:
                problems.append(f"{where}: page not in corpus")
                continue
            sections = {s.anchor: s for s in parse_sections(pages[evidence.doc_id])}
            section = sections.get(evidence.anchor)
            if section is None:
                problems.append(f"{where}: anchor not on page")
            elif normalize(evidence.quote) not in normalize(f"{section.heading}\n{section.body}"):
                problems.append(f"{where}: quote not found in section")
    return problems

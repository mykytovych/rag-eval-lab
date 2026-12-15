"""Golden dataset: questions with evidence quotes, validated against the corpus (ADR-007).

An answerable question needs one or more facts; each fact can be found in one or more places.
"""

from collections import Counter
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rag_eval_lab.ingest.chunking import parse_sections

MAX_QUOTE_WORDS = 20


class Location(BaseModel):
    """A place in the corpus that states a fact: a short exact quote from one section."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    anchor: str
    quote: str


class Fact(BaseModel):
    """Something the answer needs. Finding any one of its locations is enough."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alternatives: tuple[Location, ...] = Field(min_length=1)


class GoldenItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    evidence: tuple[Fact, ...] = ()  # empty: the corpus does not answer the question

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
        for location in (loc for fact in item.evidence for loc in fact.alternatives):
            where = f"{item.id} ({location.doc_id}#{location.anchor})"
            if len(location.quote.split()) > MAX_QUOTE_WORDS:
                problems.append(f"{where}: quote longer than {MAX_QUOTE_WORDS} words")
            if location.doc_id not in pages:
                problems.append(f"{where}: page not in corpus")
                continue
            sections = {s.anchor: s for s in parse_sections(pages[location.doc_id])}
            section = sections.get(location.anchor)
            if section is None:
                problems.append(f"{where}: anchor not on page")
            elif normalize(location.quote) not in normalize(f"{section.heading}\n{section.body}"):
                problems.append(f"{where}: quote not found in section")
    return problems

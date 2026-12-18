"""Golden dataset: questions with evidence quotes, validated against the corpus (ADR-007).

An answerable question needs one or more facts; each fact can be found in one or more places.
"""

from collections import Counter
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_eval_lab.ingest.chunking import parse_sections

MAX_QUOTE_WORDS = 20


class Location(BaseModel):
    """A place in the corpus that states a fact: a short exact quote from one section."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    anchor: str
    quote: str

    def found_in(self, doc_id: str, normalized_text: str) -> bool:
        """Whether a chunk of page `doc_id`, with text already normalized, holds the quote."""
        return doc_id == self.doc_id and normalize(self.quote) in normalized_text


class Fact(BaseModel):
    """Something the answer needs. Finding any one of its locations is enough."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alternatives: tuple[Location, ...] = Field(min_length=1)


# What a question is meant to exercise (ADR-010): shares the section's key terms, avoids them,
# needs two facts, or has no answer in the corpus (near_miss: the topic is there, the fact not).
Kind = Literal["lexical", "paraphrase", "multi_fact", "unanswerable", "near_miss"]


class GoldenItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    kind: Kind | None = None  # the dev set v0 predates kinds
    reference_answer: str | None = None  # used to judge generated answers in stage 4
    evidence: tuple[Fact, ...] = ()  # empty: the corpus does not answer the question

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        unanswerable = self.kind in ("unanswerable", "near_miss")
        if self.kind is not None and unanswerable == self.answerable:
            raise ValueError(f"{self.id}: kind {self.kind} does not match its evidence")
        if self.kind == "multi_fact" and len(self.evidence) < 2:
            raise ValueError(f"{self.id}: a multi_fact question needs at least two facts")
        return self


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

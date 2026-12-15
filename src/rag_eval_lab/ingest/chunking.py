"""Split a cleaned page into chunks: fixed-size token windows or heading sections (ADR-004)."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TokenSpans = Callable[[str], list[tuple[int, int]]]
"""Return the (start, end) character span of every token of a text, without special tokens."""

SECTION_LEVEL = 3  # headings up to H3 start a new section; deeper ones stay inside it
BREADCRUMB_SEPARATOR = " > "

_HEADING = re.compile(
    r"^(?P<marks>#{1,6})\s+(?P<title>.*?)(?:\s*\{\s*#(?P<anchor>[\w-]+)\s*\})?\s*$"
)
_FENCE = re.compile(r"^(`{3,}|~{3,})")


class Strategy(StrEnum):
    FIXED = "fixed"
    HEADING = "heading"


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy: Strategy
    max_tokens: int = Field(gt=0)
    overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> Self:
        if self.overlap >= self.max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        if self.strategy is Strategy.HEADING and self.overlap:
            raise ValueError("the heading strategy does not use overlap")
        return self

    @property
    def name(self) -> str:
        """Short identifier used as the index directory name, e.g. 'fixed-256-32'."""
        if self.strategy is Strategy.FIXED:
            return f"{self.strategy}-{self.max_tokens}-{self.overlap}"
        return f"{self.strategy}-{self.max_tokens}"


@dataclass(frozen=True)
class Section:
    titles: tuple[str, ...]  # heading path, e.g. ("First Steps", "Recap")
    anchor: str | None
    heading: str  # the heading line without its anchor; "" for text before the first heading
    body: str


@dataclass(frozen=True)
class ChunkText:
    text: str
    anchors: tuple[str, ...]  # anchors of the sections this chunk covers


def chunk_page(text: str, config: ChunkingConfig, token_spans: TokenSpans) -> list[ChunkText]:
    sections = parse_sections(text)
    if config.strategy is Strategy.FIXED:
        return chunk_fixed(sections, token_spans, config.max_tokens, config.overlap)
    return chunk_by_headings(sections, token_spans, config.max_tokens)


def parse_sections(text: str) -> list[Section]:
    """Split a page at H1-H3 headings, ignoring '#' lines inside code blocks."""
    sections: list[Section] = []
    titles: list[str] = []
    anchor: str | None = None
    heading = ""
    body: list[str] = []
    fence: str | None = None

    for line in text.split("\n"):
        if fence is not None:
            if line.strip().startswith(fence):
                fence = None
            body.append(line)
        elif match := _FENCE.match(line):
            fence = match.group(1)
            body.append(line)
        elif (match := _HEADING.match(line)) is None:
            body.append(line)
        elif len(match.group("marks")) > SECTION_LEVEL:
            body.append(f"{match.group('marks')} {match.group('title')}")
        else:
            _close_section(sections, titles, anchor, heading, body)
            level = len(match.group("marks"))
            titles = [*titles[: level - 1], match.group("title")]
            anchor = match.group("anchor") or _slug(match.group("title"))
            heading = f"{match.group('marks')} {match.group('title')}"
            body = []

    _close_section(sections, titles, anchor, heading, body)
    return sections


def _slug(title: str) -> str:
    """Anchor for a heading that has no explicit `{ #id }`, in the style MkDocs uses."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _close_section(
    sections: list[Section], titles: list[str], anchor: str | None, heading: str, body: list[str]
) -> None:
    text = "\n".join(body).strip()
    if heading or text:
        sections.append(Section(tuple(titles), anchor, heading, text))


def chunk_fixed(
    sections: list[Section], token_spans: TokenSpans, max_tokens: int, overlap: int
) -> list[ChunkText]:
    """Slide a window of `max_tokens` tokens over the whole page, `overlap` tokens shared."""
    pieces = ["\n\n".join(part for part in (s.heading, s.body) if part) for s in sections]
    text = "\n\n".join(pieces)

    starts: list[int] = []
    offset = 0
    for piece in pieces:
        starts.append(offset)
        offset += len(piece) + 2  # the "\n\n" separator

    chunks: list[ChunkText] = []
    for begin, end in _windows(token_spans(text), max_tokens, overlap):
        anchors = tuple(
            section.anchor
            for section, start, piece in zip(sections, starts, pieces, strict=True)
            if section.anchor and start < end and start + len(piece) > begin
        )
        chunks.append(ChunkText(_trim(text[begin:end], token_spans, max_tokens), anchors))
    return chunks


def chunk_by_headings(
    sections: list[Section], token_spans: TokenSpans, max_tokens: int
) -> list[ChunkText]:
    """One chunk per section, split further when too long; each starts with a breadcrumb."""
    chunks: list[ChunkText] = []
    for section in sections:
        if not section.body:
            continue
        breadcrumb = BREADCRUMB_SEPARATOR.join(section.titles)
        header = f"{breadcrumb}\n\n" if breadcrumb else ""
        budget = max_tokens - len(token_spans(header))
        if budget <= 0:
            raise ValueError(f"breadcrumb {breadcrumb!r} does not fit in {max_tokens} tokens")
        anchors = (section.anchor,) if section.anchor else ()
        for part in _pack(_blocks(section.body), "\n\n", token_spans, budget):
            chunks.append(ChunkText(header + part, anchors))
    return chunks


def _blocks(text: str) -> list[str]:
    """Paragraphs separated by blank lines; a fenced code block is never split here."""
    blocks: list[str] = []
    current: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        if fence is None and not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
        if fence is None:
            if match := _FENCE.match(line):
                fence = match.group(1)
        elif line.strip().startswith(fence):
            fence = None
    if current:
        blocks.append("\n".join(current))
    return blocks


def _pack(units: list[str], separator: str, token_spans: TokenSpans, max_tokens: int) -> list[str]:
    """Greedily join units into parts of at most `max_tokens`; split units that are too long."""
    pieces = [piece for unit in units for piece in _fit(unit, token_spans, max_tokens)]
    parts: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(token_spans(separator.join([*current, piece]))) > max_tokens:
            parts.append(separator.join(current))
            current = []
        current.append(piece)
    if current:
        parts.append(separator.join(current))
    return parts


def _fit(text: str, token_spans: TokenSpans, max_tokens: int) -> list[str]:
    """Return `text` unchanged if it fits; otherwise split it by lines, then by tokens."""
    spans = token_spans(text)
    if len(spans) <= max_tokens:
        return [text]
    if "\n" in text:
        return _pack(text.split("\n"), "\n", token_spans, max_tokens)
    return [_trim(text[b:e], token_spans, max_tokens) for b, e in _windows(spans, max_tokens, 0)]


def _trim(text: str, token_spans: TokenSpans, max_tokens: int) -> str:
    """Shorten a window cut out of a longer text until it re-tokenises into `max_tokens`.

    A window that starts inside a word can tokenise into more tokens than it spanned in the
    full text (the word's tail becomes a word of its own), so its count must be checked again.
    """
    spans = token_spans(text)
    while len(spans) > max_tokens:
        text = text[: spans[max_tokens][0]].rstrip()
        spans = token_spans(text)
    return text


def _windows(spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Character ranges of consecutive windows of `size` tokens that share `overlap` tokens."""
    windows: list[tuple[int, int]] = []
    for first in range(0, len(spans), size - overlap):
        window = spans[first : first + size]
        windows.append((window[0][0], window[-1][1]))
        if first + size >= len(spans):
            break
    return windows

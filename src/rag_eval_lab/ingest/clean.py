"""Turn a FastAPI docs page into plain markdown suitable for chunking (ADR-003).

Heading anchors such as `{ #request-body }` are left in place: the chunker reads them as
section identifiers and removes them from the chunk text.
"""

import html
import re
from pathlib import Path

INCLUDE_BASE = Path("docs/en")  # include paths in the pages are relative to this directory
INCLUDE_ROOT = Path("docs_src")  # includes must resolve inside this directory

_FENCE = re.compile(r"^(`{3,}|~{3,})\s*(\S*)")
_INCLUDE = re.compile(r"^\{\*\s+(?P<path>\S+)(?P<options>[^*]*)\*\}\s*$")
_OLD_INCLUDE = re.compile(r"^\{!>?\s*(?P<path>\S+?)\s*!\}\s*$")
_LINE_RANGE = re.compile(r"\bln\[(?P<ranges>[\d:,\s]+)\]")
_ADMONITION = re.compile(r"^\s*/{3,}\s*(?P<kind>\w+)?(?:\s*\|\s*(?P<title>.*?))?\s*$")
_JINJA_EXPRESSION = re.compile(r"\{\{.*?\}\}")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[(?P<text>[^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^<>]*)?/?>")
_HTML_COMMENT = re.compile(r"<!--.*?-->")
_INNER_SPACES = re.compile(r"(?<=\S) {2,}")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")

_LANGUAGES = {".py": "python", ".js": "javascript", ".html": "html"}


def clean_page(raw: str, corpus_root: Path) -> str:
    """Return the cleaned text of one page. `corpus_root` is the checkout with `docs_src/`."""
    lines = _strip_front_matter(raw.replace("\r\n", "\n")).split("\n")
    out: list[str] = []
    fence: str | None = None  # the opening fence marker while inside a code block
    language = ""

    for line in lines:
        if fence is not None:
            if line.strip().startswith(fence):
                fence = None
                out.append(line)
            elif match := _OLD_INCLUDE.match(line):
                # Old-style includes sit inside a fence that the page already opened.
                out.extend(_read_include(match.group("path"), "", corpus_root))
            elif language == "console":
                # Terminal output is rendered with <font>/<span> colour markup.
                out.append(_strip_html(line))
            else:
                out.append(line)
            continue

        if match := _FENCE.match(line):
            fence, language = match.group(1), match.group(2).lower()
            out.append(f"{fence}{language}")
        elif match := _INCLUDE.match(line):
            path = match.group("path")
            code = _read_include(path, match.group("options"), corpus_root)
            if code:
                out.extend(["```" + _LANGUAGES.get(Path(path).suffix, ""), *code, "```"])
        elif match := _ADMONITION.match(line):
            out.extend(_admonition_label(match.group("kind"), match.group("title")))
        elif "{%" not in line:
            out.append(_clean_prose(line))

    return _MANY_BLANK_LINES.sub("\n\n", "\n".join(out)).strip() + "\n"


def _strip_front_matter(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[end + len("\n---\n") :]
    return text


def _read_include(path: str, options: str, corpus_root: Path) -> list[str]:
    """Return the lines of an included file; nothing for paths outside docs_src.

    The file is only read as text, never imported or executed (ADR-002).
    """
    target = (corpus_root / INCLUDE_BASE / path).resolve()
    if not target.is_relative_to((corpus_root / INCLUDE_ROOT).resolve()):
        return []
    lines = target.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n").split("\n")
    if match := _LINE_RANGE.search(options):
        lines = _select_lines(lines, match.group("ranges"))
    return lines


def _select_lines(lines: list[str], ranges: str) -> list[str]:
    """Apply an `ln[a:b,c]` option: 1-based, inclusive line numbers."""
    selected: list[str] = []
    for part in ranges.replace(" ", "").split(","):
        start, _, end = part.partition(":")
        selected.extend(lines[int(start) - 1 : int(end or start)])
    return selected


def _admonition_label(kind: str | None, title: str | None) -> list[str]:
    """`/// tip` -> `Tip:`; `//// tab | Python 3.10+` -> `Python 3.10+:`; `///` -> nothing."""
    if kind is None:
        return []
    if kind == "tab":
        return [f"{title}:"] if title else []
    label = kind.capitalize()
    return [f"{label}: {title}" if title else f"{label}:"]


def _clean_prose(line: str) -> str:
    line = _JINJA_EXPRESSION.sub("", line)
    line = _IMAGE.sub("", line)
    line = _LINK.sub(r"\g<text>", line)
    # Removed markup leaves double spaces; leading indentation is meaningful and kept.
    return _INNER_SPACES.sub(" ", _strip_html(line)).rstrip()


def _strip_html(line: str) -> str:
    return html.unescape(_HTML_TAG.sub("", _HTML_COMMENT.sub("", line)))

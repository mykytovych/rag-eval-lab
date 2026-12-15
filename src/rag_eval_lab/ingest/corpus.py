"""Fetch the pinned FastAPI docs and select the pages that belong to the corpus (ADR-003)."""

import shutil
import subprocess
from pathlib import Path

from rag_eval_lab.ingest.clean import clean_page

REPO_URL = "https://github.com/fastapi/fastapi.git"
COMMIT = "37949d8ed5ff3be17e3ef776e8dd41f991707001"  # tag 0.168.1
DOCS_DIR = Path("docs/en/docs")
# Only what the corpus needs: the English pages, the code they include and the license.
SPARSE_PATTERNS = ("/docs/en/docs/**/*.md", "/docs_src/", "/LICENSE")

# Pages that are not usage documentation. Paths are relative to DOCS_DIR, POSIX style.
EXCLUDED_FILES = frozenset(
    {
        "release-notes.md",
        "_llm-test.md",
        "agent-banner.md",
        "translation-banner.md",
        "management.md",
        "newsletter.md",
        "external-links.md",  # generated list of repositories
        "fastapi-people.md",  # generated list of contributors
    }
)
EXCLUDED_DIRS = frozenset({"reference"})


def _git(*args: str, cwd: Path) -> str:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to fetch the corpus")
    # Arguments are constants or our own paths, never user input; no shell is involved.
    result = subprocess.run(  # noqa: S603
        [git, "-c", "core.autocrlf=false", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def fetch_corpus(target: Path) -> None:
    """Sparse-checkout the docs at COMMIT into `target`; no-op if it is already there.

    Git checks the hash of every object it receives, and the final HEAD is compared with the
    pinned commit, so the files on disk are exactly the reviewed snapshot.
    """
    if (target / ".git").exists():
        if _git("rev-parse", "HEAD", cwd=target) != COMMIT:
            raise RuntimeError(f"{target} is not at pinned commit {COMMIT}; delete it and re-run")
        return
    target.mkdir(parents=True, exist_ok=True)
    _git("init", "--quiet", cwd=target)
    _git("remote", "add", "origin", REPO_URL, cwd=target)
    _git("sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS, cwd=target)
    _git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", COMMIT, cwd=target)
    _git("checkout", "--quiet", "--detach", COMMIT, cwd=target)
    if _git("rev-parse", "HEAD", cwd=target) != COMMIT:
        raise RuntimeError(f"checkout of {target} does not match pinned commit {COMMIT}")


def is_included(doc_id: str) -> bool:
    """`doc_id` is a page path relative to DOCS_DIR in POSIX form, e.g. 'tutorial/body.md'."""
    if not doc_id.endswith(".md") or doc_id in EXCLUDED_FILES:
        return False
    return doc_id.split("/", 1)[0] not in EXCLUDED_DIRS


def list_pages(corpus_root: Path) -> list[str]:
    """Return the doc ids of all corpus pages, sorted for a stable order."""
    docs = corpus_root / DOCS_DIR
    ids = (path.relative_to(docs).as_posix() for path in docs.rglob("*.md"))
    return sorted(doc_id for doc_id in ids if is_included(doc_id))


def load_clean_pages(corpus_root: Path) -> dict[str, str]:
    """Cleaned text of every corpus page, keyed by doc id, in `list_pages` order."""
    docs = corpus_root / DOCS_DIR
    return {
        doc_id: clean_page((docs / doc_id).read_text(encoding="utf-8"), corpus_root)
        for doc_id in list_pages(corpus_root)
    }

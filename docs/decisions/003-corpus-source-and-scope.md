# ADR-003: Corpus source, scope and cleaning

- Status: accepted
- Date: 2026-12-15

## Context

The corpus is the English FastAPI documentation (MIT, "Copyright (c) 2018 Sebastián Ramírez";
the license grant names "associated documentation files"). At tag `0.168.1`:

- `docs/en/docs/` holds 159 `.md` files, 1.54 MB in total. `release-notes.md` alone is 748 KB.
- Code examples are not in the markdown. They are pulled from about 500 files in `docs_src/`
  with an include directive: `{* ../../docs_src/body/tutorial001.py hl[5:9] *}`.
- Pages contain non-content markup: heading anchors (`## Request Body { #request-body }`),
  admonitions (`/// tip` ... `///`), console output rendered as HTML (`<div class="termy">`,
  `<font color=...>`), `<abbr>`, `<img>`.

The golden dataset will reference this corpus, so it must be exactly reproducible.

## Options (how to obtain it)

| Option | Pros | Cons |
|---|---|---|
| a. Fetch script: sparse git checkout of `docs/en/docs`, `docs_src` and `LICENSE`, verifying HEAD equals a pinned commit SHA | Git verifies every object hash, so content cannot be swapped unnoticed; repository holds only our own code | Needs network on first run and in CI |
| b. Vendor a copy (about 1 MB) into the repository | Fully offline; simplest | Third-party content in our git history |

## Decision

Option a, pinned to commit `37949d8ed5ff3be17e3ef776e8dd41f991707001` (tag `0.168.1`). The
checkout lives in `data/corpus/` and is ignored by git. Checkout uses `core.autocrlf=false` so
content hashes are identical on Windows and Linux.

Scope: every `.md` under `docs/en/docs/` except

- `release-notes.md`: a changelog; questions about it are about versions, not usage, and it is
  half of the corpus;
- `reference/`: auto-generated API stubs with no prose;
- pages that are not documentation: `_llm-test.md`, banners, `newsletter.md`, `management.md`,
  and the template-generated lists `external-links.md` and `fastapi-people.md`.

This leaves 127 pages.

Cleaning:

- Includes are replaced by the referenced file's text in a fenced code block. The `ln[a:b]`
  option (1-based, inclusive line range) is honoured; highlight options are dropped. The older
  `{!path!}` form, which appears inside an existing fence, inserts only the file content.
- An include path must resolve inside `docs_src/`; otherwise the include is dropped. One page
  (`how-to/configure-swagger-ui.md`) includes FastAPI's own source code and loses that snippet.
  Files are read as text and never imported or executed (ADR-002).
- YAML front matter and Jinja template statements outside code blocks are removed.
- Heading anchors are removed from the text but kept as chunk metadata: `document + anchor` is a
  stable identifier for golden labels that does not depend on chunking. Two pages have headings
  without an explicit anchor; those get a slug of the heading title.
- HTML tags are removed (their inner text is kept), entities are unescaped, images are removed.
- Admonition markers become a plain label line (`/// tip` becomes `Tip:`).

## Consequences

- Questions about version history cannot be answered; this is listed under Limitations.
- Code examples are part of the chunks, so questions like "how do I declare a request body"
  can retrieve the code itself.
- The cleaner is tied to FastAPI's markdown dialect. Another corpus needs another cleaner.

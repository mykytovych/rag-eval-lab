from pathlib import Path

import pytest

from rag_eval_lab.ingest.clean import clean_page


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "docs/en/docs").mkdir(parents=True)
    src = tmp_path / "docs_src/body"
    src.mkdir(parents=True)
    (src / "tutorial001.py").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
    (tmp_path / "docs_src/item.html").write_text("<h1>{{ id }}</h1>\n", encoding="utf-8")
    (tmp_path / "outside.py").write_text("secret = 1\n", encoding="utf-8")
    return tmp_path


def test_include_is_inlined_as_fenced_code(corpus: Path) -> None:
    raw = "Intro\n\n{* ../../docs_src/body/tutorial001.py hl[2] *}\n"
    assert clean_page(raw, corpus) == "Intro\n\n```python\nline1\nline2\nline3\nline4\n```\n"


def test_include_line_range_is_one_based_and_inclusive(corpus: Path) -> None:
    raw = "{* ../../docs_src/body/tutorial001.py ln[2:3] hl[2] *}\n"
    assert clean_page(raw, corpus) == "```python\nline2\nline3\n```\n"


def test_include_line_range_accepts_several_parts(corpus: Path) -> None:
    raw = "{* ../../docs_src/body/tutorial001.py ln[1,3:4] *}\n"
    assert clean_page(raw, corpus) == "```python\nline1\nline3\nline4\n```\n"


def test_include_outside_docs_src_is_dropped(corpus: Path) -> None:
    raw = "Before\n\n{* ../../outside.py *}\n\nAfter\n"
    assert clean_page(raw, corpus) == "Before\n\nAfter\n"


def test_old_style_include_inside_fence_inserts_only_the_content(corpus: Path) -> None:
    raw = '```jinja hl_lines="1"\n{!../../docs_src/item.html!}\n```\n'
    assert clean_page(raw, corpus) == "```jinja\n<h1>{{ id }}</h1>\n```\n"


def test_missing_include_inside_docs_src_fails_loudly(corpus: Path) -> None:
    with pytest.raises(FileNotFoundError):
        clean_page("{* ../../docs_src/body/missing.py *}\n", corpus)


def test_admonitions_become_plain_labels(corpus: Path) -> None:
    raw = "/// tip\n\nUse it.\n\n///\n\n/// note | Technical Details\n\nMore.\n\n///\n"
    assert clean_page(raw, corpus) == "Tip:\n\nUse it.\n\nNote: Technical Details\n\nMore.\n"


def test_indented_admonition_inside_a_list_is_recognised(corpus: Path) -> None:
    raw = "* step\n\n    /// note\n\n    Detail.\n\n    ///\n"
    assert clean_page(raw, corpus) == "* step\n\nNote:\n\n    Detail.\n"


def test_tabs_keep_only_their_title(corpus: Path) -> None:
    raw = "//// tab | Python 3.10+\n\ncode\n\n////\n"
    assert clean_page(raw, corpus) == "Python 3.10+:\n\ncode\n"


def test_html_is_stripped_from_prose_but_inner_text_kept(corpus: Path) -> None:
    raw = '<abbr title="User Interfaces">UIs</abbr> &amp; <img src="/a.png"> docs\n'
    assert clean_page(raw, corpus) == "UIs & docs\n"


def test_html_comments_are_removed(corpus: Path) -> None:
    assert clean_page("<!-- only-mkdocs -->\nText <!-- fmt:off --> here\n", corpus) == "Text here\n"


def test_console_output_loses_colour_markup(corpus: Path) -> None:
    raw = '<div class="termy">\n\n```console\n$ <font color="#4E9A06">fastapi</font> dev\n```\n'
    assert clean_page(raw, corpus) == "```console\n$ fastapi dev\n```\n"


def test_python_code_is_kept_verbatim(corpus: Path) -> None:
    raw = '```Python hl_lines="2"\nif a < b:\n    return "<b>bold</b>"\n```\n'
    assert clean_page(raw, corpus) == '```python\nif a < b:\n    return "<b>bold</b>"\n```\n'


def test_links_keep_text_and_images_are_removed(corpus: Path) -> None:
    raw = "See [Async](../async.md#in-a-hurry) ![logo](img/logo.png)now\n"
    assert clean_page(raw, corpus) == "See Async now\n"


def test_front_matter_and_jinja_are_removed(corpus: Path) -> None:
    raw = (
        "---\ninclude_yaml: x\n---\n\n# Title\n\n"
        "{% for r in repos %}\n{{ r.name }} star\n{% endfor %}\n"
    )
    assert clean_page(raw, corpus) == "# Title\n\n star\n"


def test_heading_anchors_are_left_for_the_chunker(corpus: Path) -> None:
    assert clean_page("## Request Body { #request-body }\n", corpus) == (
        "## Request Body { #request-body }\n"
    )

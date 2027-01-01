from pathlib import Path

import numpy as np
import pytest
from fakes import FakeEmbedder

from rag_eval_lab.cache import SqliteCache
from rag_eval_lab.index import load_index
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.ingest.corpus import DOCS_DIR
from rag_eval_lab.ingest.pipeline import ingest

CONFIG = ChunkingConfig(strategy=Strategy.HEADING, max_tokens=20)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "docs_src").mkdir(parents=True)
    write_page(root, "a.md", "# A { #a }\n\nAlpha text.\n\n## A2 { #a2 }\n\nMore alpha.\n")
    write_page(root, "tutorial/b.md", "# B { #b }\n\nBeta text.\n")
    return root


def write_page(root: Path, doc_id: str, text: str) -> None:
    path = root / DOCS_DIR / doc_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run(corpus: Path, index_dir: Path, embedder: FakeEmbedder) -> tuple[int, int, int, bool]:
    cache = SqliteCache(index_dir.parent / f"{index_dir.name}.sqlite")
    stats = ingest(corpus, index_dir, CONFIG, embedder, cache, corpus_commit="test")
    return stats.unchanged, stats.removed, stats.embedded_chunks, stats.written


def test_first_run_embeds_every_chunk_and_aligns_vectors(corpus: Path, tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    assert run(corpus, tmp_path / "index", embedder) == (0, 0, 3, True)

    index = load_index(tmp_path / "index")
    assert index is not None
    assert [c.chunk_id for c in index.chunks] == ["a.md:0", "a.md:1", "tutorial/b.md:0"]
    assert index.chunks[1].text == "A > A2\n\nMore alpha."
    assert index.chunks[1].anchors == ("a2",)
    np.testing.assert_array_equal(index.vectors, FakeEmbedder().embed(embedder.embedded))


def test_second_run_is_a_no_op(corpus: Path, tmp_path: Path) -> None:
    run(corpus, tmp_path / "index", FakeEmbedder())
    manifest = tmp_path / "index/manifest.json"
    before = manifest.stat().st_mtime_ns

    embedder = FakeEmbedder()
    assert run(corpus, tmp_path / "index", embedder) == (2, 0, 0, False)
    assert embedder.embedded == []
    assert manifest.stat().st_mtime_ns == before


def test_changed_page_is_the_only_one_re_embedded(corpus: Path, tmp_path: Path) -> None:
    run(corpus, tmp_path / "index", FakeEmbedder())
    old = load_index(tmp_path / "index")
    write_page(corpus, "tutorial/b.md", "# B { #b }\n\nBeta text, edited.\n")

    embedder = FakeEmbedder()
    assert run(corpus, tmp_path / "index", embedder) == (1, 0, 1, True)
    assert embedder.embedded == ["B\n\nBeta text, edited."]

    new = load_index(tmp_path / "index")
    assert old is not None and new is not None
    np.testing.assert_array_equal(new.vectors[:2], old.vectors[:2])  # page a.md reused


def test_removed_page_disappears_from_the_index(corpus: Path, tmp_path: Path) -> None:
    run(corpus, tmp_path / "index", FakeEmbedder())
    (corpus / DOCS_DIR / "tutorial/b.md").unlink()

    assert run(corpus, tmp_path / "index", FakeEmbedder()) == (1, 1, 0, True)
    index = load_index(tmp_path / "index")
    assert index is not None
    assert {c.doc_id for c in index.chunks} == {"a.md"}
    assert index.vectors.shape == (2, 8)


def test_another_model_rebuilds_everything(corpus: Path, tmp_path: Path) -> None:
    run(corpus, tmp_path / "index", FakeEmbedder())
    assert run(corpus, tmp_path / "index", FakeEmbedder("other")) == (0, 0, 3, True)


def test_another_configuration_takes_equal_chunks_from_the_cache(
    corpus: Path, tmp_path: Path
) -> None:
    cache = SqliteCache(tmp_path / "embeddings.sqlite")
    ingest(corpus, tmp_path / "first", CONFIG, FakeEmbedder(), cache)
    write_page(corpus, "c.md", "# C { #c }\n\nGamma text.\n")
    larger = ChunkingConfig(strategy=Strategy.HEADING, max_tokens=30)

    embedder = FakeEmbedder()
    stats = ingest(corpus, tmp_path / "second", larger, embedder, cache)

    assert (stats.cached_chunks, stats.embedded_chunks) == (3, 1)
    assert embedder.embedded == ["C\n\nGamma text."]


def test_chunks_longer_than_the_embedder_limit_are_refused(corpus: Path, tmp_path: Path) -> None:
    config = ChunkingConfig(strategy=Strategy.HEADING, max_tokens=FakeEmbedder.max_tokens + 1)
    with pytest.raises(ValueError, match="limit"):
        ingest(corpus, tmp_path / "index", config, FakeEmbedder(), SqliteCache(tmp_path / "c"))

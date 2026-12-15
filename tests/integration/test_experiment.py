from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeEmbedder
from numpy.typing import NDArray
from pydantic import ValidationError

from rag_eval_lab.eval.experiment import (
    ExperimentConfig,
    Grid,
    comparison_markdown,
    run_experiment,
    summarize,
    write_results,
)
from rag_eval_lab.eval.golden import Fact, GoldenItem, GoldenSet, Location
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.ingest.corpus import DOCS_DIR
from rag_eval_lab.retrieval.build import RetrieverName

HEADING = ChunkingConfig(strategy=Strategy.HEADING, max_tokens=20)
FIXED = ChunkingConfig(strategy=Strategy.FIXED, max_tokens=8, overlap=2)


def config(baseline: str = "heading-20_bm25") -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        golden=Path("golden.yaml"),
        baseline=baseline,
        grid=Grid(
            chunking=[HEADING, FIXED],
            retriever=[RetrieverName.BM25, RetrieverName.HYBRID],
            reranker=[False, True],
        ),
    )


def test_grid_expands_to_every_combination_with_readable_names() -> None:
    names = [run.name for run in config().runs()]
    assert len(names) == 8
    assert names[:4] == [
        "heading-20_bm25",
        "heading-20_bm25_rerank",
        "heading-20_hybrid",
        "heading-20_hybrid_rerank",
    ]
    assert "fixed-8-2_hybrid_rerank" in names


def test_baseline_must_be_one_of_the_runs() -> None:
    with pytest.raises(ValidationError, match="baseline"):
        config(baseline="heading-20_dense")


class ShortFirstReranker:
    """Prefers shorter passages; deterministic and easy to reason about."""

    def score(self, query: str, passages: Sequence[str]) -> NDArray[np.float32]:
        return np.array([-len(p) for p in passages], dtype=np.float32)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "docs_src").mkdir(parents=True)
    pages = {
        "a.md": "# Alpha { #alpha }\n\nThe alpha page explains request bodies in detail.\n",
        "b.md": "# Beta { #beta }\n\nBeta covers background tasks after the response.\n",
    }
    for doc_id, text in pages.items():
        (root / DOCS_DIR / doc_id).parent.mkdir(parents=True, exist_ok=True)
        (root / DOCS_DIR / doc_id).write_text(text, encoding="utf-8")
    return root


GOLDEN = GoldenSet(
    version="test",
    items=(
        GoldenItem(
            id="q1",
            question="background tasks after the response",
            evidence=(
                Fact(alternatives=(Location(doc_id="b.md", anchor="beta", quote="background"),)),
            ),
        ),
        GoldenItem(
            id="q2",
            question="request bodies",
            evidence=(
                Fact(alternatives=(Location(doc_id="a.md", anchor="alpha", quote="request"),)),
            ),
        ),
    ),
)


def test_experiment_builds_indexes_evaluates_and_writes_reproducible_results(
    corpus: Path, tmp_path: Path
) -> None:
    cfg = config()
    provenance = {"git_commit": "abc1234", "golden_version": "test"}

    def run_once(out: Path) -> Path:
        results = run_experiment(
            cfg, GOLDEN, corpus, tmp_path / "index", FakeEmbedder(), ShortFirstReranker()
        )
        return write_results(cfg, summarize(cfg, results, "fake", provenance), out)

    first = run_once(tmp_path / "results1")
    second = run_once(tmp_path / "results2")

    assert (tmp_path / "index/heading-20/manifest.json").exists()
    assert (tmp_path / "index/fixed-8-2/manifest.json").exists()
    files = sorted(p.name for p in first.iterdir())
    assert len(files) == 9  # 8 runs + comparison.md
    for name in files:  # no timestamps: identical inputs give identical files
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_summary_has_intervals_and_a_zero_difference_for_the_baseline(
    corpus: Path, tmp_path: Path
) -> None:
    cfg = config()
    results = run_experiment(
        cfg, GOLDEN, corpus, tmp_path / "index", FakeEmbedder(), ShortFirstReranker()
    )
    summaries = summarize(cfg, results, "fake", {"git_commit": "abc1234", "golden_version": "t"})

    baseline = summaries["heading-20_bm25"]
    assert baseline["questions"] == 2
    assert baseline["metrics"]["recall@10"] == {"mean": 1.0, "low": 1.0, "high": 1.0}
    assert baseline["vs_baseline"]["ndcg@10"] == {"mean": 0.0, "low": 0.0, "high": 0.0}
    assert summaries["heading-20_bm25_rerank"]["config"]["rerank_depth"] == 30

    table = comparison_markdown(cfg, summaries)
    assert "| heading-20_bm25 |" in table and "| baseline |" in table


def test_a_rerank_run_without_a_reranker_is_an_error(corpus: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a reranker"):
        run_experiment(config(), GOLDEN, corpus, tmp_path / "index", FakeEmbedder(), None)

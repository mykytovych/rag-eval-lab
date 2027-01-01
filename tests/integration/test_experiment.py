from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeEmbedder
from numpy.typing import NDArray
from pydantic import ValidationError

from rag_eval_lab.cache import SqliteCache
from rag_eval_lab.eval.experiment import (
    ExperimentConfig,
    Grid,
    by_kind,
    comparison_markdown,
    run_experiment,
    summarize,
    write_results,
)
from rag_eval_lab.eval.golden import Fact, GoldenItem, GoldenSet, Location
from rag_eval_lab.eval.retrieval_eval import QuestionResult, RetrievalReport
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
            cfg,
            GOLDEN,
            corpus,
            tmp_path / "index",
            FakeEmbedder(),
            ShortFirstReranker(),
            SqliteCache(tmp_path / "cache"),
        )
        return write_results(cfg, summarize(cfg, GOLDEN, results, "fake", provenance), out)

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
        cfg,
        GOLDEN,
        corpus,
        tmp_path / "index",
        FakeEmbedder(),
        ShortFirstReranker(),
        SqliteCache(tmp_path / "cache"),
    )
    summaries = summarize(
        cfg, GOLDEN, results, "fake", {"git_commit": "abc1234", "golden_version": "t"}
    )

    baseline = summaries["heading-20_bm25"]
    assert baseline["questions"] == 2
    assert baseline["metrics"]["recall@10"] == {"mean": 1.0, "low": 1.0, "high": 1.0}
    assert baseline["vs_baseline"]["ndcg@10"] == {"mean": 0.0, "low": 0.0, "high": 0.0}
    assert summaries["heading-20_bm25_rerank"]["config"]["rerank_depth"] == 30

    table = comparison_markdown(cfg, summaries)
    assert "| heading-20_bm25 |" in table and "| baseline |" in table
    assert baseline["by_kind"] == {}  # GOLDEN has no kinds, as in the dev set
    assert "by question kind" not in table


def test_a_rerank_run_without_a_reranker_is_an_error(corpus: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a reranker"):
        run_experiment(
            config(),
            GOLDEN,
            corpus,
            tmp_path / "index",
            FakeEmbedder(),
            None,
            SqliteCache(tmp_path / "cache"),
        )


def _item(id: str, kind: str) -> GoldenItem:
    fact = Fact(alternatives=(Location(doc_id="a.md", anchor="alpha", quote="request"),))
    return GoldenItem.model_validate(
        {"id": id, "question": "q", "kind": kind, "evidence": [fact.model_dump()]}
    )


def _result(id: str, ndcg: float) -> QuestionResult:
    return QuestionResult(id=id, metrics={"ndcg@10": ndcg}, unreachable=0, retrieved=())


def test_by_kind_averages_the_primary_metric_within_each_kind() -> None:
    golden = GoldenSet(
        version="t",
        items=(_item("q1", "lexical"), _item("q2", "paraphrase"), _item("q3", "lexical")),
    )
    report = RetrievalReport((_result("q1", 1.0), _result("q2", 0.25), _result("q3", 0.0)))

    # lexical: mean of 1.0 and 0.0 is 0.5; a quarter of the resamples draw q3 twice (mean 0),
    # another quarter q1 twice (mean 1), so the 2.5% and 97.5% percentiles are 0 and 1.
    # paraphrase: a single question, so every resample has the same mean.
    assert by_kind(report, golden) == {
        "lexical": {"questions": 2, "ndcg@10": {"mean": 0.5, "low": 0.0, "high": 1.0}},
        "paraphrase": {"questions": 1, "ndcg@10": {"mean": 0.25, "low": 0.25, "high": 0.25}},
    }


def test_comparison_has_a_by_kind_table_when_questions_have_kinds(
    corpus: Path, tmp_path: Path
) -> None:
    cfg = config()
    golden = GoldenSet(
        version="t", items=tuple(i.model_copy(update={"kind": "lexical"}) for i in GOLDEN.items)
    )
    results = run_experiment(
        cfg,
        golden,
        corpus,
        tmp_path / "index",
        FakeEmbedder(),
        ShortFirstReranker(),
        SqliteCache(tmp_path / "cache"),
    )
    table = comparison_markdown(
        cfg, summarize(cfg, golden, results, "fake", {"git_commit": "x", "golden_version": "t"})
    )

    assert "## ndcg@10 by question kind" in table
    assert "| run | lexical (n=2) |" in table

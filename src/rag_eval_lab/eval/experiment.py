"""YAML-configured retrieval experiments: a grid of runs, metrics with intervals (ADR-013)."""

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_eval_lab.cache import SqliteCache
from rag_eval_lab.embeddings import Embedder
from rag_eval_lab.eval.golden import GoldenSet
from rag_eval_lab.eval.retrieval_eval import METRICS, RetrievalReport, evaluate_retrieval
from rag_eval_lab.eval.stats import Interval, bootstrap_difference, bootstrap_mean
from rag_eval_lab.index import load_index
from rag_eval_lab.ingest.chunking import ChunkingConfig
from rag_eval_lab.ingest.corpus import COMMIT
from rag_eval_lab.ingest.pipeline import ingest
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import (
    RERANK_DEPTH,
    RERANKER_REPO,
    RERANKER_REVISION,
    Reranker,
    RerankingRetriever,
)

PRIMARY_METRIC = "ndcg@10"


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunking: ChunkingConfig
    retriever: RetrieverName
    reranker: bool

    @property
    def name(self) -> str:
        return f"{self.chunking.name}_{self.retriever}" + ("_rerank" if self.reranker else "")


class Grid(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunking: list[ChunkingConfig] = Field(min_length=1)
    retriever: list[RetrieverName] = Field(min_length=1)
    reranker: list[bool] = Field(min_length=1)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    golden: Path
    baseline: str  # name of the run that differences are computed against
    query_instruction: bool = True
    grid: Grid

    def runs(self) -> list[RunConfig]:
        return [
            RunConfig(chunking=c, retriever=r, reranker=rr)
            for c, r, rr in product(self.grid.chunking, self.grid.retriever, self.grid.reranker)
        ]

    @model_validator(mode="after")
    def _check_baseline(self) -> Self:
        names = [run.name for run in self.runs()]
        if len(set(names)) != len(names):
            raise ValueError("the grid produces duplicate run names")
        if self.baseline not in names:
            raise ValueError(f"baseline {self.baseline!r} is not one of the runs: {names}")
        return self


def load_experiment(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class RunResult:
    run: RunConfig
    report: RetrievalReport


def run_experiment(
    config: ExperimentConfig,
    golden: GoldenSet,
    corpus_root: Path,
    index_root: Path,
    embedder: Embedder,
    reranker: Reranker | None,
    cache: SqliteCache,
) -> list[RunResult]:
    """Build any missing index, then evaluate every run of the grid on the golden set."""
    for chunking in config.grid.chunking:
        ingest(corpus_root, index_root / chunking.name, chunking, embedder, cache)

    instruction = BGE_QUERY_INSTRUCTION if config.query_instruction else ""
    results = []
    for run in config.runs():
        index = load_index(index_root / run.chunking.name)
        if index is None:
            raise RuntimeError(f"index {run.chunking.name} was not built")
        retriever = build_retriever(run.retriever, index, embedder, instruction)
        if run.reranker:
            if reranker is None:
                raise ValueError(f"run {run.name} needs a reranker")
            retriever = RerankingRetriever(retriever, reranker)
        results.append(RunResult(run, evaluate_retrieval(retriever, golden.items, index.chunks)))
    return results


def _interval(i: Interval) -> dict[str, float]:
    return {"mean": round(i.mean, 4), "low": round(i.low, 4), "high": round(i.high, 4)}


def by_kind(report: RetrievalReport, golden: GoldenSet) -> dict[str, dict[str, Any]]:
    """The primary metric per question kind; questions without a kind are left out."""
    kinds = {item.id: item.kind for item in golden.items}
    groups: dict[str, list[float]] = {}
    for q in report.questions:
        kind = kinds[q.id]
        if kind is not None:
            groups.setdefault(kind, []).append(q.metrics[PRIMARY_METRIC])
    return {
        kind: {"questions": len(values), PRIMARY_METRIC: _interval(bootstrap_mean(values))}
        for kind, values in sorted(groups.items())
    }


def summarize(
    config: ExperimentConfig,
    golden: GoldenSet,
    results: list[RunResult],
    embedder_id: str,
    provenance: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """One JSON-ready record per run: configuration, provenance, metrics and differences."""
    baseline = next(r for r in results if r.run.name == config.baseline).report
    summaries = {}
    for result in results:
        report = result.report
        summaries[result.run.name] = {
            "experiment": config.name,
            "run": result.run.name,
            "config": {
                "chunking": result.run.chunking.model_dump(mode="json"),
                "retriever": str(result.run.retriever),
                "reranker": f"{RERANKER_REPO}@{RERANKER_REVISION}" if result.run.reranker else None,
                "rerank_depth": RERANK_DEPTH if result.run.reranker else None,
                "query_instruction": config.query_instruction,
                "embedding_model": embedder_id,
            },
            "provenance": provenance,
            "questions": len(report.questions),
            "metrics": {m: _interval(bootstrap_mean(report.values(m))) for m in METRICS},
            "vs_baseline": {
                m: _interval(bootstrap_difference(report.values(m), baseline.values(m)))
                for m in METRICS
            },
            "by_kind": by_kind(report, golden),
            "per_question": [
                {
                    "id": q.id,
                    "metrics": {m: round(v, 4) for m, v in q.metrics.items()},
                    "unreachable": q.unreachable,
                    "retrieved": list(q.retrieved),
                }
                for q in report.questions
            ],
        }
    return summaries


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    # Fixed arguments, no shell, no user input.
    result = subprocess.run([git, *args], capture_output=True, text=True, check=False)  # noqa: S603
    return result.stdout.strip() if result.returncode == 0 else None


def provenance(golden_path: Path, golden: GoldenSet) -> dict[str, Any]:
    """What produced a result: code commit, dirty flag, golden set and corpus versions."""
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": None if status is None else bool(status),
        "golden_path": golden_path.as_posix(),
        "golden_version": golden.version,
        "golden_sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest(),
        "corpus_commit": COMMIT,
    }


def comparison_markdown(config: ExperimentConfig, summaries: dict[str, dict[str, Any]]) -> str:
    """Runs sorted by the primary metric, each value with its 95% interval."""

    def cell(i: dict[str, float]) -> str:
        return f"{i['mean']:.2f} [{i['low']:.2f}, {i['high']:.2f}]"

    first = next(iter(summaries.values()))
    lines = [
        f"# {config.name}",
        "",
        f"Golden `{first['provenance']['golden_version']}`, {first['questions']} answerable "
        f"questions, commit `{first['provenance']['git_commit'][:7]}`. Values are means with "
        "95% paired bootstrap intervals (ADR-011); the last column is the difference in "
        f"{PRIMARY_METRIC} to the baseline `{config.baseline}`.",
        "",
        "| run | " + " | ".join(METRICS) + f" | Δ {PRIMARY_METRIC} |",
        "|---" * (len(METRICS) + 2) + "|",
    ]
    ranked = sorted(summaries.values(), key=lambda s: -s["metrics"][PRIMARY_METRIC]["mean"])
    for s in ranked:
        cells = [cell(s["metrics"][m]) for m in METRICS]
        delta = (
            "baseline" if s["run"] == config.baseline else cell(s["vs_baseline"][PRIMARY_METRIC])
        )
        lines.append(f"| {s['run']} | " + " | ".join(cells) + f" | {delta} |")

    kinds = first["by_kind"]
    if kinds:
        lines += [
            "",
            f"## {PRIMARY_METRIC} by question kind",
            "",
            "| run | " + " | ".join(f"{k} (n={v['questions']})" for k, v in kinds.items()) + " |",
            "|---" * (len(kinds) + 1) + "|",
        ]
        for s in ranked:
            cells = [cell(s["by_kind"][k][PRIMARY_METRIC]) for k in kinds]
            lines.append(f"| {s['run']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_results(
    config: ExperimentConfig, summaries: dict[str, dict[str, Any]], results_root: Path
) -> Path:
    out = results_root / config.name
    out.mkdir(parents=True, exist_ok=True)
    for name, summary in summaries.items():
        (out / f"{name}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    (out / "comparison.md").write_text(
        comparison_markdown(config, summaries), encoding="utf-8", newline="\n"
    )
    return out

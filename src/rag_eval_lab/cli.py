"""Command-line interface: `ingest`, `ask`, `eval` and `report`."""

import json
import sys
import time
from io import TextIOWrapper
from pathlib import Path
from typing import Annotated

import typer
import yaml

from rag_eval_lab.cache import CachedLLM, SqliteCache
from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.eval.experiment import (
    load_experiment,
    provenance,
    run_experiment,
    summarize,
    write_results,
)
from rag_eval_lab.eval.gate import find_regressions
from rag_eval_lab.eval.golden import GoldenSet, load_golden, validate_golden
from rag_eval_lab.eval.retrieval_eval import METRICS, evaluate_retrieval
from rag_eval_lab.generation import GeneratedAnswer, answer_question
from rag_eval_lab.index import Index, load_index
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.ingest.corpus import fetch_corpus, load_clean_pages
from rag_eval_lab.ingest.pipeline import ingest as run_ingest
from rag_eval_lab.llm import GENERATOR_MODEL, LLM, OllamaLLM
from rag_eval_lab.report import format_report
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever, ensure_reranker

app = typer.Typer(no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Directory for the corpus, models and indexes.")]


def _corpus_root(data_dir: Path) -> Path:
    return data_dir / "corpus" / "fastapi"


def _embedder(data_dir: Path) -> OnnxEmbedder:
    return OnnxEmbedder(ensure_model(data_dir / "models" / "bge-small-en-v1.5"))


def _embedding_cache(data_dir: Path) -> SqliteCache:
    return SqliteCache(data_dir / "cache" / "embeddings.sqlite")


@app.callback()
def main() -> None:
    """RAG over the FastAPI docs with a measurable evaluation harness."""


@app.command()
def ingest(
    strategy: Annotated[Strategy, typer.Option(help="Chunking strategy.")] = Strategy.HEADING,
    max_tokens: Annotated[int, typer.Option(help="Maximum chunk size in tokens.")] = 384,
    overlap: Annotated[int, typer.Option(help="Overlap in tokens (fixed only).")] = 0,
    data_dir: DataDir = Path("data"),
) -> None:
    """Fetch the corpus and model if needed, then build or update the index."""
    config = ChunkingConfig(strategy=strategy, max_tokens=max_tokens, overlap=overlap)
    index_dir = data_dir / "index" / config.name

    fetch_corpus(_corpus_root(data_dir))
    embedder = _embedder(data_dir)

    started = time.perf_counter()
    stats = run_ingest(
        _corpus_root(data_dir), index_dir, config, embedder, _embedding_cache(data_dir)
    )
    elapsed = time.perf_counter() - started

    typer.echo(
        f"{index_dir}: {stats.documents} pages ({stats.unchanged} unchanged, "
        f"{stats.removed} removed), {stats.chunks} chunks, "
        f"{stats.embedded_chunks} embedded and {stats.cached_chunks} from the cache "
        f"in {elapsed:.1f}s" + ("" if stats.written else "; already up to date")
    )


def _golden(path: Path, data_dir: Path) -> GoldenSet:
    """Load a golden set and stop if any label does not match the corpus."""
    golden_set = load_golden(path)
    problems = validate_golden(golden_set, load_clean_pages(_corpus_root(data_dir)))
    if problems:
        typer.echo("Golden set does not match the corpus:\n  " + "\n  ".join(problems), err=True)
        raise typer.Exit(1)
    return golden_set


def _reranker(data_dir: Path) -> CrossEncoderReranker:
    return CrossEncoderReranker(ensure_reranker(data_dir / "models" / "ms-marco-MiniLM-L6-v2"))


def _index(name: str, data_dir: Path) -> Index:
    loaded = load_index(data_dir / "index" / name)
    if loaded is None:
        raise typer.BadParameter(f"no index {name!r}; run `rag-eval-lab ingest` first")
    return loaded


def _retriever(
    name: RetrieverName, rerank: bool, index: Index, query_instruction: bool, data_dir: Path
) -> Retriever:
    embedder = None if name is RetrieverName.BM25 else _embedder(data_dir)
    instruction = BGE_QUERY_INSTRUCTION if query_instruction else ""
    retriever = build_retriever(name, index, embedder, instruction)
    return RerankingRetriever(retriever, _reranker(data_dir)) if rerank else retriever


def format_answer(generated: GeneratedAnswer) -> str:
    """The answer followed by the pages its citations point to."""
    lines = [generated.answer.text.strip()]
    if generated.answer.citations:
        lines += ["", "Sources:"]
    for n in generated.answer.citations:
        chunk = generated.chunks[n - 1]
        anchor = f"#{chunk.anchors[0]}" if chunk.anchors else ""
        lines.append(f"[{n}] {chunk.doc_id}{anchor}")
    return "\n".join(lines)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="A question about FastAPI.")],
    index: Annotated[str, typer.Option(help="Index name, e.g. heading-384.")] = "heading-384",
    retriever: Annotated[RetrieverName, typer.Option(help="Retriever.")] = RetrieverName.HYBRID,
    rerank: Annotated[bool, typer.Option(help="Rerank with the cross-encoder.")] = True,
    model: Annotated[str, typer.Option(help="Ollama model that answers.")] = GENERATOR_MODEL,
    cache: Annotated[bool, typer.Option(help="Reuse the reply to an identical request.")] = True,
    data_dir: DataDir = Path("data"),
) -> None:
    """Answer a question from the docs, with sources. Needs Ollama: `docker compose up -d`."""
    built = _retriever(retriever, rerank, _index(index, data_dir), True, data_dir)
    llm: LLM = OllamaLLM(model)
    if cache:
        llm = CachedLLM(llm, SqliteCache(data_dir / "cache" / "answers.sqlite"))
    try:
        generated = answer_question(
            question, built, llm, trace_file=data_dir / "traces" / "ask.jsonl"
        )
    except RuntimeError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    # Models write characters that a redirected Windows console (cp1252) cannot encode.
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    typer.echo(format_answer(generated))


@app.command()
def report(
    traces: Annotated[Path, typer.Option(help="Trace file to summarise.")] = Path(
        "data/traces/ask.jsonl"
    ),
) -> None:
    """Show p50/p95 latency, tokens, estimated cost and cache hit rate of traced requests."""
    if not traces.exists():
        raise typer.BadParameter(f"no traces in {traces}; ask a question first")
    lines = traces.read_text(encoding="utf-8").splitlines()
    typer.echo(format_report([json.loads(line) for line in lines]))


@app.command("eval")
def evaluate(
    config: Annotated[
        Path | None, typer.Option(help="Experiment YAML: evaluate its whole grid.")
    ] = None,
    index: Annotated[str, typer.Option(help="Index name, e.g. heading-384.")] = "heading-384",
    retriever: Annotated[RetrieverName, typer.Option(help="Retriever.")] = RetrieverName.HYBRID,
    rerank: Annotated[bool, typer.Option(help="Rerank with the cross-encoder.")] = False,
    golden: Annotated[Path, typer.Option(help="Golden set YAML.")] = Path(
        "data/golden/golden_v0.yaml"
    ),
    baseline: Annotated[
        Path | None, typer.Option(help="YAML of metric means; fail if one drops below them.")
    ] = None,
    query_instruction: Annotated[
        bool, typer.Option(help="Prefix dense queries with the bge retrieval instruction.")
    ] = True,
    data_dir: DataDir = Path("data"),
    results_dir: Annotated[Path, typer.Option(help="Where experiment results go.")] = Path(
        "results"
    ),
) -> None:
    """Evaluate one retriever, or with --config a whole experiment, on a golden set."""
    if config is not None:
        _run_experiment(config, data_dir, results_dir)
        return

    loaded = _index(index, data_dir)
    golden_set = _golden(golden, data_dir)
    built = _retriever(retriever, rerank, loaded, query_instruction, data_dir)
    report = evaluate_retrieval(built, golden_set.items, loaded.chunks)

    typer.echo(
        f"index={index} retriever={retriever} rerank={rerank} golden={golden_set.version} "
        f"questions={len(report.questions)} query_instruction={query_instruction}"
    )
    typer.echo(f"{'id':<12}" + "".join(f"{m:>11}" for m in METRICS) + "  note")
    for q in report.questions:
        note = f"{q.unreachable} quote(s) in no chunk" if q.unreachable else ""
        typer.echo(f"{q.id:<12}" + "".join(f"{q.metrics[m]:>11.2f}" for m in METRICS) + f"  {note}")
    typer.echo(f"{'mean':<12}" + "".join(f"{report.mean(m):>11.3f}" for m in METRICS))

    if baseline is not None:
        expected = yaml.safe_load(baseline.read_text(encoding="utf-8"))
        regressions = find_regressions({m: report.mean(m) for m in METRICS}, expected)
        if regressions:
            typer.echo("Regression:\n  " + "\n  ".join(regressions), err=True)
            raise typer.Exit(1)
        typer.echo(f"no regression against {baseline}")


def _run_experiment(path: Path, data_dir: Path, results_dir: Path) -> None:
    config = load_experiment(path)
    golden_set = _golden(config.golden, data_dir)
    fetch_corpus(_corpus_root(data_dir))
    embedder = _embedder(data_dir)
    reranker = _reranker(data_dir) if any(run.reranker for run in config.runs()) else None
    origin = provenance(config.golden, golden_set)

    started = time.perf_counter()
    results = run_experiment(
        config,
        golden_set,
        _corpus_root(data_dir),
        data_dir / "index",
        embedder,
        reranker,
        _embedding_cache(data_dir),
    )
    summaries = summarize(config, golden_set, results, embedder.model_id, origin)
    out = write_results(config, summaries, results_dir)
    typer.echo(f"{len(results)} runs in {time.perf_counter() - started:.0f}s -> {out}")
    typer.echo(f"table: {out / 'comparison.md'}")

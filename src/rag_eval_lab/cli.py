"""Command-line interface: `ingest` and `eval` (more commands arrive in later stages)."""

import time
from pathlib import Path
from typing import Annotated

import typer

from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.eval.golden import load_golden, validate_golden
from rag_eval_lab.eval.retrieval_eval import evaluate_retrieval
from rag_eval_lab.index import load_index
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.ingest.corpus import fetch_corpus, load_clean_pages
from rag_eval_lab.ingest.pipeline import ingest as run_ingest
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION

app = typer.Typer(no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Directory for the corpus, models and indexes.")]


def _corpus_root(data_dir: Path) -> Path:
    return data_dir / "corpus" / "fastapi"


def _embedder(data_dir: Path) -> OnnxEmbedder:
    return OnnxEmbedder(ensure_model(data_dir / "models" / "bge-small-en-v1.5"))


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
    stats = run_ingest(_corpus_root(data_dir), index_dir, config, embedder)
    elapsed = time.perf_counter() - started

    typer.echo(
        f"{index_dir}: {stats.documents} pages ({stats.unchanged} unchanged, "
        f"{stats.removed} removed), {stats.chunks} chunks, "
        f"{stats.embedded_chunks} embedded in {elapsed:.1f}s"
        + ("" if stats.written else "; already up to date")
    )


@app.command("eval")
def evaluate(
    index: Annotated[str, typer.Option(help="Index name, e.g. heading-384.")] = "heading-384",
    retriever: Annotated[RetrieverName, typer.Option(help="Retriever.")] = RetrieverName.HYBRID,
    k: Annotated[int, typer.Option(help="Cut-off rank for the metrics.")] = 10,
    golden: Annotated[Path, typer.Option(help="Golden set YAML.")] = Path(
        "data/golden/golden_v0.yaml"
    ),
    query_instruction: Annotated[
        bool, typer.Option(help="Prefix dense queries with the bge retrieval instruction.")
    ] = True,
    data_dir: DataDir = Path("data"),
) -> None:
    """Evaluate a retriever on the golden set: recall@k, MRR@k and nDCG@k."""
    loaded = load_index(data_dir / "index" / index)
    if loaded is None:
        raise typer.BadParameter(f"no index {index!r}; run `rag-eval-lab ingest` first")
    golden_set = load_golden(golden)
    problems = validate_golden(golden_set, load_clean_pages(_corpus_root(data_dir)))
    if problems:
        typer.echo("Golden set does not match the corpus:\n  " + "\n  ".join(problems), err=True)
        raise typer.Exit(1)

    embedder = None if retriever is RetrieverName.BM25 else _embedder(data_dir)
    instruction = BGE_QUERY_INSTRUCTION if query_instruction else ""
    report = evaluate_retrieval(
        build_retriever(retriever, loaded, embedder, instruction),
        golden_set.items,
        loaded.chunks,
        k,
    )

    typer.echo(
        f"index={index} retriever={retriever} k={k} golden={golden_set.version} "
        f"questions={len(report.questions)} query_instruction={query_instruction}"
    )
    typer.echo(f"{'id':<12}{'recall':>8}{'RR':>8}{'nDCG':>8}  note")
    for q in report.questions:
        note = f"{q.unreachable} quote(s) in no chunk" if q.unreachable else ""
        typer.echo(f"{q.id:<12}{q.recall:>8.2f}{q.reciprocal_rank:>8.2f}{q.ndcg:>8.2f}  {note}")
    typer.echo(f"{'mean':<12}{report.recall:>8.3f}{report.mrr:>8.3f}{report.ndcg:>8.3f}")

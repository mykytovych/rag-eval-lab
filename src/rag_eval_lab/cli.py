"""Command-line interface: `rag-eval-lab ingest` (more commands arrive in later stages)."""

import time
from pathlib import Path
from typing import Annotated

import typer

from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.ingest.chunking import ChunkingConfig, Strategy
from rag_eval_lab.ingest.corpus import fetch_corpus
from rag_eval_lab.ingest.pipeline import ingest as run_ingest

app = typer.Typer(no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Directory for the corpus, models and indexes.")]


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
    corpus_root = data_dir / "corpus" / "fastapi"
    index_dir = data_dir / "index" / config.name

    fetch_corpus(corpus_root)
    embedder = OnnxEmbedder(ensure_model(data_dir / "models" / "bge-small-en-v1.5"))

    started = time.perf_counter()
    stats = run_ingest(corpus_root, index_dir, config, embedder)
    elapsed = time.perf_counter() - started

    typer.echo(
        f"{index_dir}: {stats.documents} pages ({stats.unchanged} unchanged, "
        f"{stats.removed} removed), {stats.chunks} chunks, "
        f"{stats.embedded_chunks} embedded in {elapsed:.1f}s"
        + ("" if stats.written else "; already up to date")
    )

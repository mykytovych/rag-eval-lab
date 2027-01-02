"""Trace a sample of golden questions, asked twice, for `rag-eval-lab report`.

Usage: uv run python scripts/trace_workload.py GOLDEN_YAML N OUT_JSONL

Needs Ollama (`docker compose up -d`). Every question is asked once with an empty cache and then
once more, so the second round shows what a cache hit saves. The hit rate follows from this design
and says nothing about real traffic.
"""

import random
import sys
import tempfile
from pathlib import Path

from rag_eval_lab.cache import CachedLLM, SqliteCache
from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.generation import answer_question
from rag_eval_lab.index import load_index
from rag_eval_lab.llm import GENERATOR_MODEL, OllamaLLM, UnfinishedReplyError
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever, ensure_reranker

DATA = Path("data")
INDEX = "heading-384"
SEED = 0


def main(golden_path: Path, n: int, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; traces of two runs must not be mixed")
    index = load_index(DATA / "index" / INDEX)
    if index is None:
        raise SystemExit(f"no index {INDEX}; run `rag-eval-lab ingest` first")
    embedder = OnnxEmbedder(ensure_model(DATA / "models" / "bge-small-en-v1.5"))
    reranker = CrossEncoderReranker(ensure_reranker(DATA / "models" / "ms-marco-MiniLM-L6-v2"))
    retriever = RerankingRetriever(
        build_retriever(RetrieverName.HYBRID, index, embedder, BGE_QUERY_INSTRUCTION), reranker
    )
    questions = [item.question for item in load_golden(golden_path).items]
    sample = random.Random(SEED).sample(questions, n)  # noqa: S311 - sampling, not security

    model = OllamaLLM(GENERATOR_MODEL)
    model.complete("Reply with OK.", "OK")  # load the model so loading is not timed
    with tempfile.TemporaryDirectory() as folder:
        llm = CachedLLM(model, SqliteCache(Path(folder) / "answers.sqlite"))
        for round_ in (1, 2):
            for i, question in enumerate(sample, 1):
                try:
                    answer_question(question, retriever, llm, trace_file=out)
                except UnfinishedReplyError as error:
                    print(error)
                print(f"round {round_}: {i}/{n}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))

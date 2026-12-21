"""Compare candidate generator models on the dev set, for the model choice ADR.

Usage: uv run python scripts/compare_generators.py OUT_DIR MODEL[:think|:nothink] [MODEL ...]

Every model answers every question of golden v0 with the same retrieval (heading-384, hybrid,
reranked, top 5). Prints speed and the checks that need no LLM, and writes each model's answers
to OUT_DIR/<model>.json for reading. A model name may end in ":nothink" to switch thinking off.
Ollama must be running (`docker compose up -d`) with the models pulled.
"""

import json
import sys
from pathlib import Path
from statistics import fmean, median

from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.eval.generation_eval import evaluate_generation
from rag_eval_lab.eval.generation_metrics import summarize_checks
from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.index import load_index
from rag_eval_lab.llm import OllamaLLM
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever, ensure_reranker

DATA = Path("data")
GOLDEN = Path("data/golden/golden_v0.yaml")
INDEX = "heading-384"


def main(out_dir: Path, models: list[str]) -> None:
    index = load_index(DATA / "index" / INDEX)
    if index is None:
        raise SystemExit(f"no index {INDEX}; run `rag-eval-lab ingest` first")
    embedder = OnnxEmbedder(ensure_model(DATA / "models" / "bge-small-en-v1.5"))
    reranker = CrossEncoderReranker(ensure_reranker(DATA / "models" / "ms-marco-MiniLM-L6-v2"))
    retriever = RerankingRetriever(
        build_retriever(RetrieverName.HYBRID, index, embedder, BGE_QUERY_INSTRUCTION), reranker
    )
    items = load_golden(GOLDEN).items
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in models:
        name = spec.removesuffix(":nothink")
        llm = OllamaLLM(name, think=False if name != spec else None)
        llm.complete("Reply with OK.", "OK")  # load the model so loading is not timed
        results = evaluate_generation(retriever, llm, items)

        seconds = [r.seconds for r in results]
        summary = summarize_checks([r.checks for r in results])
        cells = " ".join(f"{k}={'-' if v is None else f'{v:.2f}'}" for k, v in summary.items())
        print(f"{spec}: median {median(seconds):.1f}s, mean {fmean(seconds):.1f}s; {cells}")

        records = [
            {
                "id": r.item.id,
                "question": r.item.question,
                "reference": r.item.reference_answer,
                "answer": r.generated.answer.text,
                "citations": list(r.generated.answer.citations),
                "sources": [c.chunk_id for c in r.generated.chunks],
                "seconds": round(r.seconds, 1),
            }
            for r in results
        ]
        path = out_dir / f"{spec.replace(':', '_')}.json"
        path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:])

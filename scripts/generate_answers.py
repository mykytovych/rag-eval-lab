"""Answer every question of a golden set with the chosen generator, for judging and labelling.

Usage: uv run python scripts/generate_answers.py GOLDEN_YAML OUT_DIR

Uses the best retrieval configuration (heading-384, hybrid, reranked, top 5) and the generator of
ADR-018. OUT_DIR/run.json records what produced the answers. Each answer is appended to
OUT_DIR/answers.jsonl as soon as it is ready, so an interrupted run continues where it stopped.
Ollama must be running (`docker compose up -d`) with the model pulled.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rag_eval_lab.embeddings import OnnxEmbedder, ensure_model
from rag_eval_lab.eval.experiment import provenance
from rag_eval_lab.eval.generation_eval import GenerationResult, evaluate_generation
from rag_eval_lab.eval.generation_metrics import AnswerChecks, summarize_checks
from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.index import load_index
from rag_eval_lab.llm import GENERATOR_MODEL, MAX_REPLY_TOKENS, NUM_CTX, OllamaLLM
from rag_eval_lab.retrieval.build import RetrieverName, build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever, ensure_reranker

DATA = Path("data")
INDEX = "heading-384"


def to_record(result: GenerationResult) -> dict[str, Any]:
    return {
        "id": result.item.id,
        "kind": result.item.kind,
        "question": result.item.question,
        "answer": result.generated.answer.text,
        "chunk_ids": [c.chunk_id for c in result.generated.chunks],
        "citations": list(result.generated.answer.citations),
        "checks": asdict(result.checks),
        "seconds": round(result.seconds, 1),
    }


def check_same_run(path: Path, run: dict[str, Any]) -> None:
    """Record what produces the answers, or refuse to mix them with those of another run."""
    if not path.exists():
        path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n")
        return
    # The answers written so far make the working tree dirty, so that flag may differ.
    earlier = json.loads(path.read_text(encoding="utf-8"))
    if {**earlier, "git_dirty": None} != {**run, "git_dirty": None}:
        raise SystemExit(f"{path} is from a different run; use another output directory")


def main(golden_path: Path, out_dir: Path) -> None:
    index = load_index(DATA / "index" / INDEX)
    if index is None:
        raise SystemExit(f"no index {INDEX}; run `rag-eval-lab ingest` first")
    embedder = OnnxEmbedder(ensure_model(DATA / "models" / "bge-small-en-v1.5"))
    reranker = CrossEncoderReranker(ensure_reranker(DATA / "models" / "ms-marco-MiniLM-L6-v2"))
    retriever = RerankingRetriever(
        build_retriever(RetrieverName.HYBRID, index, embedder, BGE_QUERY_INSTRUCTION), reranker
    )
    golden = load_golden(golden_path)
    llm = OllamaLLM(GENERATOR_MODEL)

    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "index": INDEX,
        "retriever": "hybrid_rerank",
        "model": llm.model_id,
        "context_tokens": NUM_CTX,
        "max_reply_tokens": MAX_REPLY_TOKENS,
    }
    check_same_run(out_dir / "run.json", {**config, **provenance(golden_path, golden)})

    answers = out_dir / "answers.jsonl"
    lines = answers.read_text(encoding="utf-8").splitlines() if answers.exists() else []
    records = [json.loads(line) for line in lines]
    done = {r["id"] for r in records}
    for item in golden.items:
        if item.id in done:
            continue
        record = to_record(evaluate_generation(retriever, llm, [item])[0])
        records.append(record)
        with answers.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record) + "\n")
        print(f"{len(records)}/{len(golden.items)} {item.id}: {record['seconds']}s", flush=True)

    summary = summarize_checks([AnswerChecks(**r["checks"]) for r in records])
    print("; ".join(f"{k}={'-' if v is None else f'{v:.2f}'}" for k, v in summary.items()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))

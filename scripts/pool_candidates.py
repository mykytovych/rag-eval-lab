"""List the sections that any run of an experiment grid retrieves for golden questions.

Usage: uv run python scripts/pool_candidates.py EXPERIMENT.yaml GOLDEN.yaml [ID,ID,...]

Pooling, as in TREC (ADR-007): every run's top 10 is mapped to sections, which are shown with
the number of runs that retrieved them and the start of their prose. A reviewer then decides
which sections answer the question on their own. Labelled locations are marked with `*`.
Indexes must exist; run the experiment once to build them.
"""

import re
import sys
from pathlib import Path

import yaml

from rag_eval_lab.embeddings import OnnxEmbedder
from rag_eval_lab.eval.experiment import load_experiment
from rag_eval_lab.index import load_index
from rag_eval_lab.ingest.chunking import parse_sections
from rag_eval_lab.ingest.corpus import load_clean_pages
from rag_eval_lab.retrieval import Retriever
from rag_eval_lab.retrieval.build import build_retriever
from rag_eval_lab.retrieval.dense import BGE_QUERY_INSTRUCTION
from rag_eval_lab.retrieval.rerank import CrossEncoderReranker, RerankingRetriever

DATA = Path("data")
_CODE = re.compile(r"```.*?```", re.S)


def main(experiment_path: Path, golden_path: Path, wanted: set[str] | None) -> None:
    experiment = load_experiment(experiment_path)
    # Read the raw YAML: drafts may still fail validation while alternatives are being added.
    items = yaml.safe_load(golden_path.read_text(encoding="utf-8"))["items"]
    items = [i for i in items if i.get("evidence") and (wanted is None or i["id"] in wanted)]

    sections = {
        (doc_id, s.anchor): s
        for doc_id, text in load_clean_pages(DATA / "corpus/fastapi").items()
        for s in parse_sections(text)
    }
    embedder = OnnxEmbedder(DATA / "models/bge-small-en-v1.5")
    reranker = CrossEncoderReranker(DATA / "models/ms-marco-MiniLM-L6-v2")
    instruction = BGE_QUERY_INSTRUCTION if experiment.query_instruction else ""
    retrievers: list[Retriever] = []
    for run in experiment.runs():
        index = load_index(DATA / "index" / run.chunking.name)
        if index is None:
            raise SystemExit(f"index {run.chunking.name} is missing; run the experiment first")
        retriever = build_retriever(run.retriever, index, embedder, instruction)
        retrievers.append(RerankingRetriever(retriever, reranker) if run.reranker else retriever)

    for item in items:
        labelled = {
            (loc["doc_id"], loc["anchor"])
            for fact in item["evidence"]
            for loc in fact["alternatives"]
        }
        votes: dict[tuple[str, str], int] = {}
        for retriever in retrievers:
            for scored in retriever.retrieve(item["question"], 10):
                for anchor in scored.chunk.anchors:
                    key = (scored.chunk.doc_id, anchor)
                    votes[key] = votes.get(key, 0) + 1
        print(f"\n##### {item['id']}: {item['question']}")
        for key, n in sorted(votes.items(), key=lambda kv: -kv[1]):
            prose = " ".join(_CODE.sub("[code]", sections[key].body).split())
            mark = "*" if key in labelled else " "
            print(f"{mark}[{n:>2}] {key[0]}#{key[1]}: {prose[:240]}")


if __name__ == "__main__":
    ids = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    main(Path(sys.argv[1]), Path(sys.argv[2]), ids)

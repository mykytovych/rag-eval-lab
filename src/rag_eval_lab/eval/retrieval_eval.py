"""Run a retriever over the golden set and compute retrieval metrics per question."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from rag_eval_lab.eval.golden import GoldenItem, normalize
from rag_eval_lab.eval.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval import Retriever

DEPTH = 10  # chunks retrieved per question; every metric below is computed from them

Metric = Callable[[list[str], list[set[str]], set[str]], float]
METRICS: dict[str, Metric] = {
    "recall@5": lambda ranked, evidence, relevant: recall_at_k(ranked, evidence, 5),
    "recall@10": lambda ranked, evidence, relevant: recall_at_k(ranked, evidence, 10),
    "mrr@10": lambda ranked, evidence, relevant: reciprocal_rank(ranked, relevant, 10),
    "ndcg@10": lambda ranked, evidence, relevant: ndcg_at_k(ranked, evidence, 10),
}


@dataclass(frozen=True)
class QuestionResult:
    id: str
    metrics: dict[str, float]
    unreachable: int  # evidence locations whose quote no chunk in the index contains
    retrieved: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalReport:
    questions: tuple[QuestionResult, ...]

    def values(self, metric: str) -> list[float]:
        """Per-question values in question order, for bootstrapping."""
        return [q.metrics[metric] for q in self.questions]

    def mean(self, metric: str) -> float:
        return fmean(self.values(metric))


def evaluate_retrieval(
    retriever: Retriever, items: Sequence[GoldenItem], chunks: Sequence[Chunk]
) -> RetrievalReport:
    """Evaluate answerable questions only; unanswerable ones have nothing to retrieve."""
    texts = [(chunk.chunk_id, chunk.doc_id, normalize(chunk.text)) for chunk in chunks]
    results = []
    for item in (item for item in items if item.answerable):
        # Chunks holding each location's quote, then per fact the union over its alternatives.
        located = [
            [
                {
                    cid
                    for cid, doc_id, text in texts
                    if doc_id == loc.doc_id and normalize(loc.quote) in text
                }
                for loc in fact.alternatives
            ]
            for fact in item.evidence
        ]
        evidence = [set().union(*locations) for locations in located]
        relevant = set().union(*evidence)
        ranked = [scored.chunk.chunk_id for scored in retriever.retrieve(item.question, DEPTH)]
        results.append(
            QuestionResult(
                id=item.id,
                metrics={name: f(ranked, evidence, relevant) for name, f in METRICS.items()},
                unreachable=sum(
                    1 for locations in located for chunk_ids in locations if not chunk_ids
                ),
                retrieved=tuple(ranked),
            )
        )
    if not results:
        raise ValueError("the golden set has no answerable questions")
    return RetrievalReport(tuple(results))

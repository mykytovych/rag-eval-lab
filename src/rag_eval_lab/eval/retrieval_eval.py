"""Run a retriever over the golden set and compute retrieval metrics per question."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from rag_eval_lab.eval.golden import GoldenItem, normalize
from rag_eval_lab.eval.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval import Retriever


@dataclass(frozen=True)
class QuestionResult:
    id: str
    recall: float
    reciprocal_rank: float
    ndcg: float
    unreachable: int  # evidence locations whose quote no chunk in the index contains
    retrieved: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalReport:
    k: int
    questions: tuple[QuestionResult, ...]

    @property
    def recall(self) -> float:
        return fmean(q.recall for q in self.questions)

    @property
    def mrr(self) -> float:
        return fmean(q.reciprocal_rank for q in self.questions)

    @property
    def ndcg(self) -> float:
        return fmean(q.ndcg for q in self.questions)


def evaluate_retrieval(
    retriever: Retriever, items: Sequence[GoldenItem], chunks: Sequence[Chunk], k: int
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
        ranked = [scored.chunk.chunk_id for scored in retriever.retrieve(item.question, k)]
        results.append(
            QuestionResult(
                id=item.id,
                recall=recall_at_k(ranked, evidence, k),
                reciprocal_rank=reciprocal_rank(ranked, relevant, k),
                ndcg=ndcg_at_k(ranked, evidence, k),
                unreachable=sum(
                    1 for locations in located for chunk_ids in locations if not chunk_ids
                ),
                retrieved=tuple(ranked),
            )
        )
    if not results:
        raise ValueError("the golden set has no answerable questions")
    return RetrievalReport(k, tuple(results))

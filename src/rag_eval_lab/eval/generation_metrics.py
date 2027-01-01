"""Checks of generated answers that need no LLM: refusals and citations (ADR-015).

A cited excerpt is relevant if it holds an evidence quote of the question (ADR-007), the same
rule as for retrieval.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from rag_eval_lab.eval.golden import GoldenItem, normalize
from rag_eval_lab.generation import GeneratedAnswer


@dataclass(frozen=True)
class AnswerChecks:
    id: str
    answerable: bool
    refused: bool
    failed: bool  # the model produced no answer
    cited: bool  # at least one valid citation
    invalid_citations: int
    citation_precision: float | None  # share of cited excerpts holding evidence; None if none
    fact_coverage: float | None  # share of facts with cited evidence; None if unanswerable


def check_answer(item: GoldenItem, generated: GeneratedAnswer) -> AnswerChecks:
    answer = generated.answer
    cited_chunks = [generated.chunks[n - 1] for n in answer.citations]
    cited = [(c.doc_id, normalize(c.text)) for c in cited_chunks]

    def is_cited(fact_index: int) -> bool:
        locations = item.evidence[fact_index].alternatives
        return any(loc.found_in(doc_id, text) for loc in locations for doc_id, text in cited)

    def holds_evidence(doc_id: str, text: str) -> bool:
        return any(
            loc.found_in(doc_id, text) for fact in item.evidence for loc in fact.alternatives
        )

    precision = None
    if item.answerable and cited:
        precision = sum(holds_evidence(d, t) for d, t in cited) / len(cited)
    coverage = None
    if item.answerable:
        coverage = sum(is_cited(i) for i in range(len(item.evidence))) / len(item.evidence)
    return AnswerChecks(
        id=item.id,
        answerable=item.answerable,
        refused=answer.refused,
        failed=not answer.text.strip(),
        cited=bool(answer.citations),
        invalid_citations=len(answer.invalid_citations),
        citation_precision=precision,
        fact_coverage=coverage,
    )


def summarize_checks(checks: Sequence[AnswerChecks]) -> dict[str, float | None]:
    """Rates over a golden set; a rate whose group is empty is None."""

    def rate(values: list[bool]) -> float | None:
        return fmean(values) if values else None

    answerable = [c for c in checks if c.answerable]
    answered = [c for c in answerable if not c.refused and not c.failed]
    precisions = [c.citation_precision for c in answered if c.citation_precision is not None]
    coverages = [c.fact_coverage for c in answerable if c.fact_coverage is not None]
    return {
        "answered": rate([not c.refused and not c.failed for c in answerable]),
        "failed": rate([c.failed for c in checks]),
        "uncited": rate([not c.cited for c in answered]),
        "invalid_citations": rate([c.invalid_citations > 0 for c in answered]),
        "citation_precision": fmean(precisions) if precisions else None,
        "fact_coverage": fmean(coverages) if coverages else None,
        "correct_refusals": rate([c.refused for c in checks if not c.answerable]),
    }

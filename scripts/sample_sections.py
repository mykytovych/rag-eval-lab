"""Draw the stratified random sample of sections that golden v1 questions are written from.

Usage: uv run python scripts/sample_sections.py [count] [seed]

Implements ADR-010: sections with at least MIN_WORDS words of prose (code blocks excluded) are
grouped by area; `count` sections are allocated to areas in proportion to their size (largest
remainder) and drawn without replacement. Sections labelled in the dev set are excluded so dev
and test do not share evidence. The output order is shuffled, so any batch is a random subset.
"""

import re
import sys
from pathlib import Path

import numpy as np

from rag_eval_lab.eval.golden import load_golden
from rag_eval_lab.ingest.chunking import parse_sections
from rag_eval_lab.ingest.corpus import load_clean_pages

CORPUS = Path("data/corpus/fastapi")
DEV_SET = Path("data/golden/golden_v0.yaml")
AREAS = ("tutorial", "advanced", "deployment", "how-to")
MIN_WORDS = 40
_CODE = re.compile(r"```.*?```", re.S)


def area(doc_id: str) -> str:
    first = doc_id.split("/", 1)[0]
    return first if first in AREAS else "other"


def main(count: int, seed: int) -> None:
    dev = load_golden(DEV_SET)
    used = {
        (loc.doc_id, loc.anchor)
        for item in dev.items
        for fact in item.evidence
        for loc in fact.alternatives
    }
    eligible: dict[str, list[tuple[str, str, int]]] = {}
    for doc_id, text in load_clean_pages(CORPUS).items():
        for section in parse_sections(text):
            words = len(_CODE.sub(" ", section.body).split())
            if section.anchor and words >= MIN_WORDS and (doc_id, section.anchor) not in used:
                eligible.setdefault(area(doc_id), []).append((doc_id, section.anchor, words))

    total = sum(len(s) for s in eligible.values())
    quotas = {a: count * len(s) / total for a, s in sorted(eligible.items())}
    allocation = {a: int(q) for a, q in quotas.items()}
    by_remainder = sorted(quotas, key=lambda a: quotas[a] - allocation[a], reverse=True)
    for a in by_remainder[: count - sum(allocation.values())]:
        allocation[a] += 1

    rng = np.random.default_rng(seed)
    sample = []
    for a, n in allocation.items():
        picks = rng.choice(len(eligible[a]), size=n, replace=False)
        sample += [(a, *eligible[a][i]) for i in sorted(picks)]
    order = rng.permutation(len(sample))

    print(f"# seed={seed} eligible={total} " + " ".join(f"{a}={n}" for a, n in allocation.items()))
    for n, i in enumerate(order, start=1):
        a, doc_id, anchor, words = sample[i]
        print(f"{n:>3}  {a:<10} {doc_id}#{anchor}  ({words} words)")


if __name__ == "__main__":
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 52,
        int(sys.argv[2]) if len(sys.argv) > 2 else 2026,
    )

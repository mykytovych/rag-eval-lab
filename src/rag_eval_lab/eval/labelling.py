"""Saved answers and the sample of them that is labelled by hand (ADR-017)."""

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from rag_eval_lab.eval.golden import GoldenItem
from rag_eval_lab.generation import GeneratedAnswer, parse_answer
from rag_eval_lab.models import Chunk


def load_judgeable(
    path: Path, items: Sequence[GoldenItem], chunks: Sequence[Chunk]
) -> list[tuple[GoldenItem, GeneratedAnswer]]:
    """The saved answers that say something: refusals and failures have nothing to judge."""
    item_by_id = {item.id: item for item in items}
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    judgeable = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["checks"]["refused"] or record["checks"]["failed"]:
            continue
        shown = tuple(chunk_by_id[chunk_id] for chunk_id in record["chunk_ids"])
        answer = parse_answer(record["answer"], len(shown))
        generated = GeneratedAnswer(record["question"], shown, answer)
        judgeable.append((item_by_id[record["id"]], generated))
    return judgeable


def stratified_sample(kinds: Mapping[str, str], n: int, seed: int) -> list[str]:
    """`n` ids in random order, each kind in proportion to its size.

    Every kind gets its share rounded down; the largest remainders get the places left over.
    """
    if n > len(kinds):
        raise ValueError(f"cannot draw {n} from {len(kinds)}")
    groups: dict[str, list[str]] = {}
    for item_id, kind in sorted(kinds.items()):
        groups.setdefault(kind, []).append(item_id)
    shares = {kind: n * len(ids) / len(kinds) for kind, ids in groups.items()}
    sizes = {kind: int(share) for kind, share in shares.items()}
    by_remainder = sorted(shares, key=lambda kind: sizes[kind] - shares[kind])
    for kind in by_remainder[: n - sum(sizes.values())]:
        sizes[kind] += 1

    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    sample = [item_id for kind, ids in groups.items() for item_id in rng.sample(ids, sizes[kind])]
    rng.shuffle(sample)
    return sample

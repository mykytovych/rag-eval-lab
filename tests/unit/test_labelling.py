import json
from collections import Counter
from pathlib import Path

import pytest

from rag_eval_lab.eval.golden import GoldenItem
from rag_eval_lab.eval.labelling import load_judgeable, stratified_sample
from rag_eval_lab.models import Chunk


def test_only_real_answers_are_loaded_with_their_excerpts(tmp_path: Path) -> None:
    def record(item_id: str, answer: str, refused: bool, failed: bool) -> str:
        checks = {"refused": refused, "failed": failed}
        ids = [] if failed else ["b.md:0", "a.md:0"]
        fields = {"id": item_id, "question": "How?", "answer": answer, "chunk_ids": ids}
        return json.dumps({**fields, "checks": checks})

    path = tmp_path / "answers.jsonl"
    lines = [
        record("q1", "Use Depends [2].", False, False),
        record("q2", "Refused.", True, False),
        record("q3", "", False, True),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = [GoldenItem(id=i, question="How?") for i in ("q1", "q2", "q3")]
    chunks = [Chunk(chunk_id=f"{d}.md:0", doc_id=f"{d}.md", anchors=(), text=d) for d in "ab"]

    ((item, generated),) = load_judgeable(path, items, chunks)

    assert item.id == "q1"
    assert [c.text for c in generated.chunks] == ["b", "a"]  # prompt order is kept
    assert generated.answer.citations == (2,)


def test_sample_is_proportional_by_hand() -> None:
    kinds = {f"a{i}": "a" for i in range(6)} | {f"b{i}": "b" for i in range(3)} | {"c0": "c"}
    # Shares of 5 from 10: a = 3.0, b = 1.5, c = 0.5. Rounded down 3 + 1 + 0, one place is left;
    # b and c tie on the remainder and the first kind wins.
    sample = stratified_sample(kinds, 5, seed=0)
    assert Counter(kinds[i] for i in sample) == {"a": 3, "b": 2}
    assert len(set(sample)) == 5


def test_sample_depends_only_on_the_seed() -> None:
    kinds = {f"q{i}": "a" for i in range(20)}
    reordered = dict(reversed(kinds.items()))
    assert stratified_sample(kinds, 8, seed=0) == stratified_sample(reordered, 8, seed=0)
    assert stratified_sample(kinds, 8, seed=0) != stratified_sample(kinds, 8, seed=1)


def test_a_sample_larger_than_the_population_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot draw"):
        stratified_sample({"q": "a"}, 2, seed=0)

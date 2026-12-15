import pytest

from rag_eval_lab.eval.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank

RANKED = ["a", "b", "c", "d", "e"]

# Hand-computed constants: 1/log2(2) = 1, 1/log2(3) = 0.630930, 1/log2(5) = 0.430677.


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 0.5), (3, 0.5), (5, 1.0)])
def test_recall_counts_each_evidence_item_once(k: int, expected: float) -> None:
    # Quote 1 is only in "b"; quote 2 is in "d" and in "x", which was not retrieved.
    evidence = [{"b"}, {"d", "x"}]
    assert recall_at_k(RANKED, evidence, k) == expected


def test_recall_does_not_double_count_a_quote_found_twice() -> None:
    # Two overlapping windows hold the same quote: still one of two quotes found.
    assert recall_at_k(RANKED, [{"a", "b"}, {"z"}], k=5) == 0.5


def test_recall_requires_evidence() -> None:
    with pytest.raises(ValueError, match="without evidence"):
        recall_at_k(RANKED, [], k=5)


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 0.5), (5, 0.5)])
def test_reciprocal_rank_of_first_relevant(k: int, expected: float) -> None:
    assert reciprocal_rank(RANKED, {"b", "d"}, k) == expected


def test_ndcg_with_two_relevant_at_ranks_two_and_four() -> None:
    # DCG = 1/log2(3) + 1/log2(5) = 0.630930 + 0.430677 = 1.061607
    # IDCG = 1 + 1/log2(3) = 1.630930; nDCG = 0.650920
    assert ndcg_at_k(RANKED, {"b", "d"}, k=5) == pytest.approx(0.650920, abs=1e-6)


def test_ndcg_cutoff_drops_later_hits() -> None:
    # k=3: DCG = 0.630930, IDCG = 1.630930, nDCG = 0.386852
    assert ndcg_at_k(RANKED, {"b", "d"}, k=3) == pytest.approx(0.386852, abs=1e-6)


def test_ndcg_is_one_for_a_perfect_ranking() -> None:
    assert ndcg_at_k(["b", "d", "a"], {"b", "d"}, k=3) == pytest.approx(1.0)


def test_ndcg_ideal_counts_relevant_chunks_that_were_not_retrieved() -> None:
    # Relevant {b, x}; only "b" at rank 2. DCG = 0.630930, IDCG = 1.630930.
    assert ndcg_at_k(["a", "b"], {"b", "x"}, k=2) == pytest.approx(0.386852, abs=1e-6)


def test_ndcg_is_zero_without_relevant_chunks() -> None:
    assert ndcg_at_k(RANKED, set(), k=5) == 0.0

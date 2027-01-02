from rag_eval_lab.eval.gate import find_regressions

BASELINE = {"ndcg@10": 0.76, "recall@10": 0.91}


def test_a_small_drop_or_a_gain_passes() -> None:
    assert find_regressions({"ndcg@10": 0.745, "recall@10": 0.95}, BASELINE) == []


def test_each_metric_that_dropped_too_far_is_reported() -> None:
    # The limits are 0.76 - 0.02 = 0.74 and 0.91 - 0.02 = 0.89.
    (message,) = find_regressions({"ndcg@10": 0.739, "recall@10": 0.895}, BASELINE)
    assert message == "ndcg@10 is 0.7390, more than 0.02 below the baseline 0.7600"
    assert len(find_regressions({"ndcg@10": 0.5, "recall@10": 0.5}, BASELINE)) == 2

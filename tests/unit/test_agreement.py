import pytest

from rag_eval_lab.eval.agreement import measure_agreement


def test_agreement_by_hand() -> None:
    # 10 answers: 5 both yes, 2 both no, 1 only the human yes, 2 only the judge yes.
    human = [True] * 5 + [False] * 2 + [True] + [False] * 2
    judge = [True] * 5 + [False] * 2 + [False] + [True] * 2
    result = measure_agreement(human, judge)

    assert (result.both_yes, result.both_no) == (5, 2)
    assert (result.only_human_yes, result.only_judge_yes) == (1, 2)
    assert result.accuracy.mean == pytest.approx(0.7)
    # Yes rates 0.6 and 0.7: chance = 0.6 * 0.7 + 0.4 * 0.3 = 0.54; kappa = 0.16 / 0.46.
    assert result.kappa.mean == pytest.approx(0.16 / 0.46)
    assert result.kappa.low < result.kappa.mean < result.kappa.high


def test_full_agreement_has_kappa_one() -> None:
    result = measure_agreement([True, False] * 5, [True, False] * 5)
    assert (result.kappa.mean, result.kappa.low, result.kappa.high) == (1.0, 1.0, 1.0)


def test_a_judge_that_always_says_yes_has_kappa_zero_despite_high_accuracy() -> None:
    result = measure_agreement([True] * 9 + [False], [True] * 10)
    assert result.accuracy.mean == pytest.approx(0.9)
    assert result.kappa.mean == pytest.approx(0.0)


def test_different_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        measure_agreement([True], [True, False])

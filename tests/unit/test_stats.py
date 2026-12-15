import pytest

from rag_eval_lab.eval.stats import Interval, bootstrap_difference, bootstrap_mean


def test_constant_sample_has_a_zero_width_interval() -> None:
    assert bootstrap_mean([0.5] * 20) == Interval(0.5, 0.5, 0.5)


def test_interval_contains_the_sample_mean() -> None:
    result = bootstrap_mean([0.0, 0.2, 0.5, 1.0, 1.0, 0.3])
    assert result.mean == pytest.approx(0.5)
    assert result.low <= result.mean <= result.high


def test_same_seed_gives_the_same_interval() -> None:
    values = [0.1, 0.9, 0.4, 0.7, 0.0, 1.0]
    assert bootstrap_mean(values, seed=1) == bootstrap_mean(values, seed=1)
    assert bootstrap_mean(values, seed=1) != bootstrap_mean(values, seed=2)


def test_width_matches_the_normal_approximation() -> None:
    # 100 values, half 0 and half 1: standard error = sqrt(0.25 / 100) = 0.05,
    # so a 95% interval is about 0.5 +- 1.96 * 0.05 = [0.402, 0.598], width 0.196.
    result = bootstrap_mean([0.0, 1.0] * 50)
    assert result.high - result.low == pytest.approx(0.196, abs=0.02)


def test_difference_of_identical_runs_is_exactly_zero() -> None:
    values = [0.2, 0.8, 0.5]
    assert bootstrap_difference(values, values) == Interval(0.0, 0.0, 0.0)


def test_pairing_removes_shared_question_difficulty() -> None:
    # b is always a + 0.1: question difficulty varies a lot, the difference never does.
    a = [0.0, 0.9, 0.1, 0.8, 0.2, 0.7]
    b = [x + 0.1 for x in a]
    diff = bootstrap_difference(b, a)
    assert (diff.mean, diff.low, diff.high) == pytest.approx((0.1, 0.1, 0.1))


@pytest.mark.parametrize(("a", "b"), [([], []), ([1.0], [1.0, 2.0])])
def test_invalid_samples_are_rejected(a: list[float], b: list[float]) -> None:
    with pytest.raises(ValueError):
        bootstrap_difference(a, b)

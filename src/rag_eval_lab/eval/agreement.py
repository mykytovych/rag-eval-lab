"""How far the judge agrees with the manual labels (ADR-017)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rag_eval_lab.eval.stats import CONFIDENCE, RESAMPLES, SEED, Interval, bootstrap_mean


@dataclass(frozen=True)
class Agreement:
    both_yes: int
    both_no: int
    only_human_yes: int  # the judge was stricter
    only_judge_yes: int  # the judge was more lenient
    accuracy: Interval
    kappa: Interval


def _kappa(human: NDArray[np.bool_], judge: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Cohen's kappa along the last axis: agreement beyond chance, divided by its maximum.

    NaN where chance alone gives full agreement: both sides gave one and the same verdict to all.
    """
    observed = (human == judge).mean(axis=-1)
    p, q = human.mean(axis=-1), judge.mean(axis=-1)
    chance = p * q + (1 - p) * (1 - q)
    with np.errstate(invalid="ignore"):
        kappa: NDArray[np.float64] = (observed - chance) / (1 - chance)
    return kappa


def measure_agreement(human: Sequence[bool], judge: Sequence[bool]) -> Agreement:
    """Agreement on one verdict, answer by answer, with percentile bootstrap intervals."""
    if len(human) != len(judge):
        raise ValueError("labels and verdicts must have the same length")
    h, j = np.asarray(human, dtype=np.bool_), np.asarray(judge, dtype=np.bool_)
    accuracy = bootstrap_mean((h == j).tolist())

    indices = np.random.default_rng(SEED).integers(0, h.size, size=(RESAMPLES, h.size))
    tail = (1 - CONFIDENCE) / 2
    # Resamples without a defined kappa are left out.
    low, high = np.nanquantile(_kappa(h[indices], j[indices]), [tail, 1 - tail])
    return Agreement(
        both_yes=int((h & j).sum()),
        both_no=int((~h & ~j).sum()),
        only_human_yes=int((h & ~j).sum()),
        only_judge_yes=int((~h & j).sum()),
        accuracy=accuracy,
        kappa=Interval(float(_kappa(h, j)), float(low), float(high)),
    )

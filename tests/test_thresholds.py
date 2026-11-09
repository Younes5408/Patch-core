import math

import numpy as np
import pytest

from lightshift.eval.thresholds import conformal_threshold


def test_k_th_smallest_score():
    scores = np.arange(1, 21, dtype=float)[::-1]
    assert conformal_threshold(scores, 0.1) == 19.0
    assert conformal_threshold(np.arange(1, 5.0), 0.2) == 4.0


def test_infinite_below_the_minimum_size():
    assert conformal_threshold(np.arange(1, 9.0), 0.1) == math.inf
    assert conformal_threshold(np.arange(1, 10.0), 0.1) == 9.0
    assert conformal_threshold(np.arange(1, 4.0), 0.2) == math.inf
    assert conformal_threshold(np.array([]), 0.1) == math.inf


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_alpha_out_of_range(alpha):
    with pytest.raises(ValueError):
        conformal_threshold(np.arange(5.0), alpha)


def test_non_finite_scores_rejected():
    with pytest.raises(ValueError):
        conformal_threshold(np.array([1.0, np.nan, 2.0]), 0.1)

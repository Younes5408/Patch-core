import numpy as np
import pytest

from lightshift.eval.metrics import best_f1, f1_at, fpr_at, image_auroc
from lightshift.eval.pilot_intervals import condition_metrics


@pytest.mark.parametrize("scores", [[0., 1., 1., 3., 2., 0.], [1.] * 6])
def test_weighted_draw_matches_repeated_images(scores):
    s = np.array(scores)
    y = np.array([0, 0, 0, 1, 1, 1])
    weights = np.array([[1, 1, 1, 1, 1, 1], [2, 0, 1, 0, 1, 2]])
    draws = np.array(condition_metrics(s, y, weights, 1.)).T
    for result, w in zip(draws, weights):
        sample, label = np.repeat(s, w), np.repeat(y, w)
        expected = [image_auroc(sample, label), f1_at(sample, label, 1.),
                    fpr_at(sample, label, 1.), best_f1(sample, label)[0]]
        np.testing.assert_allclose(result, 100*np.array(expected))

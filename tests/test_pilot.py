import math

import numpy as np
import pandas as pd
import pytest

from lightshift.eval.metrics import image_auroc
from lightshift.eval.pilot import bootstrap_ci, condition_table, parse_condition, severity
from lightshift.journal import SCORE_COLUMNS


def _rows(category, condition, role, labels, scores):
    return [{"category": category, "condition": condition, "method": "vanilla", "seed": 0,
             "image_id": f"{category}/{role}/{condition}/{i}", "role": role, "label": label, "score": score}
            for i, (label, score) in enumerate(zip(labels, scores))]


def _table(calib_scores, conditions=("reference",), category="c"):
    rows = _rows(category, "reference", "calib", [0] * len(calib_scores), calib_scores)
    for condition in conditions:
        if condition != "reference":  # réserve décalée : scores très hauts, qui ne doivent pas compter
            rows += _rows(category, condition, "calib", [0] * len(calib_scores), [100.0] * len(calib_scores))
        rows += _rows(category, condition, "test", [0, 0, 1, 1], [5.0, 25.0, 30.0, 40.0])
    return pd.DataFrame(rows)[SCORE_COLUMNS]


def test_parse_and_severity():
    assert parse_condition("color_temp_0.2") == ("color_temp", 0.2)
    assert parse_condition("reference") == ("reference", 0.0)
    assert severity("gamma_2") == 2 and severity("contrast_0.3") == 3
    assert severity("gamma_2.5") == 2 and severity("reference") == 0
    with pytest.raises(ValueError):
        severity("gamma_9")


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(30), np.ones(30)]
    scores = np.r_[rng.normal(0, 1, 30), rng.normal(1.5, 1, 30)]
    first = bootstrap_ci(scores, labels, image_auroc, n_boot=200, seed=1)
    assert first == bootstrap_ci(scores, labels, image_auroc, n_boot=200, seed=1)
    assert first[0] <= image_auroc(scores, labels) <= first[1] and first[0] < first[1]


def test_source_threshold_comes_from_the_unshifted_reserve():
    table = condition_table(_table(np.arange(1, 21.0), ("reference", "gamma_2")), n_boot=50)
    assert list(table["threshold"]) == [19.0, 19.0]
    assert list(table["severity"]) == [0, 2] and list(table["family"]) == ["reference", "gamma"]


def test_metrics_at_source_threshold():
    row = condition_table(_table(np.arange(1, 21.0)), n_boot=50).iloc[0]
    assert row["fpr_source"] == pytest.approx(50.0)
    assert row["f1_source"] == pytest.approx(80.0)
    assert row["best_f1"] == pytest.approx(100.0) and row["auroc"] == pytest.approx(100.0)
    assert row["f1_low"] <= row["f1_source"] <= row["f1_high"]


def test_small_reserve_gives_an_infinite_threshold():
    row = condition_table(_table(np.arange(1, 6.0)), n_boot=50).iloc[0]
    assert row["threshold"] == math.inf
    assert row["fpr_source"] == 0.0 and row["f1_source"] == 0.0


def test_missing_calibration_is_an_error():
    scores = _table(np.arange(1, 21.0))
    with pytest.raises(ValueError, match="calibration"):
        condition_table(scores[scores["role"] == "test"], n_boot=50)

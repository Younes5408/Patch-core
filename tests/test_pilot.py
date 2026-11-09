import math

import numpy as np
import pandas as pd
import pytest

from lightshift.eval.metrics import image_auroc
from lightshift.data.shifts import Condition, TEST_PARAMS, VALIDATION_PARAMS
from lightshift.eval.pilot import (
    bootstrap_ci, condition_table, drift_table, parse_condition, phase_a_verdict, qr1_verdict, qr2_verdict,
    severity,
)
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


def _cond_rows(category, params, metrics):
    """Lignes de tableau : la référence puis chaque (famille, paramètre) avec les métriques données."""
    rows = [{"category": category, "condition": "reference", "family": "reference", "severity": 0,
             **metrics("reference", 0)}]
    for family, values in params.items():
        for rank, value in enumerate(values, start=1):
            name = Condition(family, value).name
            rows.append({"category": category, "condition": name, "family": family, "severity": rank,
                         **metrics(family, rank)})
    return rows


def test_drift_is_zero_for_the_reference_and_matches_a_hand_value():
    stats = pd.DataFrame({
        "category": "c", "condition": ["reference"] * 2 + ["gamma_2"] * 2, "representation": "patch",
        "channel": [0, 1, 0, 1], "mean": [0.0, 0.0, 1.0, 1.0], "std": [1.0, 2.0, 5.0, 5.0],
    })
    drift = drift_table(stats).set_index("condition")["drift"]
    assert drift["reference"] == 0.0 and drift["gamma_2"] == pytest.approx(0.75)


def _qr1_inputs(constant_category=False):
    tables, drifts = [], []
    for category in ("a", "b", "c"):
        rows = _cond_rows(category, TEST_PARAMS, lambda f, r: {})
        for i, row in enumerate(rows):
            constant = constant_category and category == "c"
            row["auroc"] = 100.0 if constant else 100.0 - i
            drifts.append({"category": category, "condition": row["condition"], "representation": "patch",
                           "drift": float(i)})
        tables += rows
    return pd.DataFrame(tables), pd.DataFrame(drifts)


def test_qr1_holds_on_a_perfectly_anticorrelated_table():
    verdict = qr1_verdict(*_qr1_inputs())
    assert verdict["median"] == pytest.approx(-1.0) and verdict["holds"] and verdict["excluded"] == []


def test_qr1_excludes_a_category_with_constant_auroc():
    verdict = qr1_verdict(*_qr1_inputs(constant_category=True))
    assert verdict["excluded"] == ["c"] and set(verdict["rho"]) == {"a", "b"}
    assert verdict["median"] == pytest.approx(-1.0)


def _qr2_table(auroc2=97.0, f1_2=60.0, best2=80.0):
    def metrics(family, rank):
        if rank == 2:
            return {"auroc": auroc2, "f1_source": f1_2, "best_f1": best2}
        return {"auroc": 99.0, "f1_source": 90.0, "best_f1": 92.0}
    return pd.DataFrame(_cond_rows("a", TEST_PARAMS, metrics) + _cond_rows("b", TEST_PARAMS, metrics))


def test_qr2_holds_and_is_refuted_on_toy_tables():
    verdict = qr2_verdict(_qr2_table())
    assert verdict["n_pairs"] == 10 and verdict["holds"]
    assert verdict["auroc_drop"] == pytest.approx(2.0) and verdict["f1_drop"] == pytest.approx(30.0)
    assert verdict["recovery"] == pytest.approx(20 / 30)
    assert not qr2_verdict(_qr2_table(auroc2=89.0))["holds_auroc"]
    assert not qr2_verdict(_qr2_table(f1_2=80.0, best2=85.0))["holds_f1"]
    assert not qr2_verdict(_qr2_table(best2=63.0))["holds_recovery"]


def test_qr2_recovery_skips_pairs_without_f1_drop():
    verdict = qr2_verdict(_qr2_table(f1_2=89.5, best2=89.5))
    assert verdict["n_recovery"] == 0 and math.isnan(verdict["recovery"]) and not verdict["holds_recovery"]


def test_phase_a_flags_a_degraded_family():
    def metrics(family, rank):
        degraded = family == "gamma" and rank == 2
        return {"f1_source": 68.0 if degraded else 88.0, "auroc": 99.0, "best_f1": 90.0}
    table = pd.DataFrame(_cond_rows("a", VALIDATION_PARAMS, metrics) + _cond_rows("b", VALIDATION_PARAMS, metrics))
    verdict = phase_a_verdict(table)
    assert verdict["f1_drop"]["gamma"] == pytest.approx(20.0)
    assert verdict["f1_drop"]["brightness"] == pytest.approx(0.0)
    assert verdict["degraded"] is True

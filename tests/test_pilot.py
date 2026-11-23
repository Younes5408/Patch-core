import math

import numpy as np
import pandas as pd
import pytest

from lightshift.data.shifts import TEST_PARAMS, VALIDATION_PARAMS, Condition
from lightshift.eval.metrics import image_auroc
from lightshift.eval.pilot import (
    bootstrap_ci, condition_table, drift_table, parse_condition, phase_a_verdict, qr1_verdict, qr2_verdict,
    severity,
)
from lightshift.journal import SCORE_COLUMNS


def _rows(category, condition, role, labels, scores):
    return [{"category": category, "condition": condition, "method": "vanilla", "seed": 0,
             "image_id": f"{category}/{role}/{condition}/{i}", "role": role, "label": y, "score": s}
            for i, (y, s) in enumerate(zip(labels, scores))]


def _table(calib_scores, conditions=("reference",), category="c"):
    n = len(calib_scores)
    rw = _rows(category, "reference", "calib", [0] * n, calib_scores)
    for cd in conditions:
        if cd != "reference":  # réserve décalée : scores très hauts, qui ne doivent pas compter
            rw += _rows(category, cd, "calib", [0] * n, [100.0] * n)
        rw += _rows(category, cd, "test", [0, 0, 1, 1], [5.0, 25.0, 30.0, 40.0])
    return pd.DataFrame(rw)[SCORE_COLUMNS]


def test_parse_and_severity():
    assert parse_condition("color_temp_0.2") == ("color_temp", 0.2)
    assert parse_condition("reference") == ("reference", 0.0)
    assert severity("gamma_2") == 2 and severity("contrast_0.3") == 3
    assert severity("gamma_2.5") == 2 and severity("reference") == 0
    with pytest.raises(ValueError):
        severity("gamma_9")


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    rg = np.random.default_rng(0)
    y = np.r_[np.zeros(30), np.ones(30)]
    s = np.r_[rg.normal(0, 1, 30), rg.normal(1.5, 1, 30)]
    a = bootstrap_ci(s, y, image_auroc, n_boot=200, seed=1)
    assert a == bootstrap_ci(s, y, image_auroc, n_boot=200, seed=1)
    assert a[0] <= image_auroc(s, y) <= a[1] and a[0] < a[1]


def test_source_threshold_comes_from_the_unshifted_reserve():
    t = condition_table(_table(np.arange(1, 21.0), ("reference", "gamma_2")), n_boot=50)
    assert list(t["threshold"]) == [19.0, 19.0]
    assert list(t["severity"]) == [0, 2] and list(t["family"]) == ["reference", "gamma"]


def test_metrics_at_source_threshold():
    r = condition_table(_table(np.arange(1, 21.0)), n_boot=50).iloc[0]
    assert r["fpr_source"] == pytest.approx(50.0)
    assert r["f1_source"] == pytest.approx(80.0)
    assert r["best_f1"] == pytest.approx(100.0) and r["auroc"] == pytest.approx(100.0)
    assert r["f1_low"] <= r["f1_source"] <= r["f1_high"]


def test_small_reserve_gives_an_infinite_threshold():
    r = condition_table(_table(np.arange(1, 6.0)), n_boot=50).iloc[0]
    assert r["threshold"] == math.inf
    assert r["fpr_source"] == 0.0 and r["f1_source"] == 0.0


def test_missing_calibration_is_an_error():
    sc = _table(np.arange(1, 21.0))
    with pytest.raises(ValueError, match="calibration"):
        condition_table(sc[sc["role"] == "test"], n_boot=50)


def _cond_rows(category, params, metrics):
    """Lignes de tableau : la référence puis chaque (famille, paramètre) avec les métriques données."""
    rw = [{"category": category, "condition": "reference", "family": "reference", "severity": 0,
           **metrics("reference", 0)}]
    for f, vs in params.items():
        for rk, v in enumerate(vs, start=1):
            rw.append({"category": category, "condition": Condition(f, v).name, "family": f, "severity": rk,
                       **metrics(f, rk)})
    return rw


def test_drift_is_zero_for_the_reference_and_matches_a_hand_value():
    st = pd.DataFrame({
        "category": "c", "condition": ["reference"] * 2 + ["gamma_2"] * 2, "representation": "patch",
        "channel": [0, 1, 0, 1], "mean": [0.0, 0.0, 1.0, 1.0], "std": [1.0, 2.0, 5.0, 5.0],
    })
    dr = drift_table(st).set_index("condition")["drift"]
    assert dr["reference"] == 0.0 and dr["gamma_2"] == pytest.approx(0.75)


def _qr1_inputs(constant_category=False):
    tb, dr = [], []
    for c in ("a", "b", "c"):
        rw = _cond_rows(c, TEST_PARAMS, lambda f, r: {})
        for i, r in enumerate(rw):
            r["auroc"] = 100.0 if (constant_category and c == "c") else 100.0 - i
            dr.append({"category": c, "condition": r["condition"], "representation": "patch", "drift": float(i)})
        tb += rw
    return pd.DataFrame(tb), pd.DataFrame(dr)


def test_qr1_holds_on_a_perfectly_anticorrelated_table():
    v = qr1_verdict(*_qr1_inputs())
    assert v["median"] == pytest.approx(-1.0) and v["holds"] and v["excluded"] == []


def test_qr1_excludes_a_category_with_constant_auroc():
    v = qr1_verdict(*_qr1_inputs(constant_category=True))
    assert v["excluded"] == ["c"] and set(v["rho"]) == {"a", "b"}
    assert v["median"] == pytest.approx(-1.0)


def _qr2_table(auroc2=97.0, f1_2=60.0, best2=80.0, fpr2=55.0):
    def mt(f, rk):
        if rk == 2:
            return {"auroc": auroc2, "f1_source": f1_2, "best_f1": best2, "fpr_source": fpr2}
        return {"auroc": 99.0, "f1_source": 90.0, "best_f1": 92.0, "fpr_source": 5.0}
    return pd.DataFrame(_cond_rows("a", TEST_PARAMS, mt) + _cond_rows("b", TEST_PARAMS, mt))


def test_qr2_holds_and_is_refuted_on_toy_tables():
    v = qr2_verdict(_qr2_table())
    assert v["n_pairs"] == 10 and v["holds"]
    assert v["auroc_drop"] == pytest.approx(2.0) and v["f1_drop"] == pytest.approx(30.0)
    assert v["recovery"] == pytest.approx(20 / 30)
    assert v["fpr_rise"] == pytest.approx(50.0) and v["holds_qr2_fpr"]
    assert not qr2_verdict(_qr2_table(auroc2=89.0))["holds_auroc"]
    assert not qr2_verdict(_qr2_table(f1_2=80.0, best2=85.0))["holds_f1"]
    assert not qr2_verdict(_qr2_table(best2=63.0))["holds_recovery"]


def test_qr2_fpr_is_judged_apart_from_qr2():
    # F1 stable mais FPR en hausse : QR2 réfutée, QR2-FPR tenue.
    v = qr2_verdict(_qr2_table(f1_2=84.0, best2=88.0, fpr2=100.0))
    assert not v["holds"] and v["holds_qr2_fpr"]
    assert not qr2_verdict(_qr2_table(fpr2=25.0))["holds_qr2_fpr"]
    assert not qr2_verdict(_qr2_table(auroc2=89.0, fpr2=100.0))["holds_qr2_fpr"]


def test_qr2_recovery_skips_pairs_without_f1_drop():
    v = qr2_verdict(_qr2_table(f1_2=89.5, best2=89.5))
    assert v["n_recovery"] == 0 and math.isnan(v["recovery"]) and not v["holds_recovery"]


def _phase_a_table(f1_gamma=68.0, fpr_gamma=10.0):
    def mt(f, rk):
        hit = f == "gamma" and rk == 2
        return {"f1_source": f1_gamma if hit else 88.0, "fpr_source": fpr_gamma if hit else 10.0,
                "auroc": 99.0, "best_f1": 90.0}
    return pd.DataFrame(_cond_rows("a", VALIDATION_PARAMS, mt) + _cond_rows("b", VALIDATION_PARAMS, mt))


def test_phase_a_flags_a_degraded_family():
    v = phase_a_verdict(_phase_a_table())
    assert v["f1_drop"]["gamma"] == pytest.approx(20.0)
    assert v["f1_drop"]["brightness"] == pytest.approx(0.0)
    assert v["degraded"] is True and v["degraded_fpr"] is False


def test_phase_a_fpr_rule_sees_what_f1_hides():
    # Règle adoptée le 2026-11-23 : hausse médiane du FPR au seuil source > 20 points.
    v = phase_a_verdict(_phase_a_table(f1_gamma=82.0, fpr_gamma=100.0))
    assert v["fpr_rise"]["gamma"] == pytest.approx(90.0)
    assert v["fpr_rise"]["brightness"] == pytest.approx(0.0)
    assert v["degraded"] is False and v["degraded_fpr"] is True
    assert phase_a_verdict(_phase_a_table(f1_gamma=82.0, fpr_gamma=30.0))["degraded_fpr"] is False

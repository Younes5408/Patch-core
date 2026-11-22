import numpy as np
import pandas as pd
import pytest

from lightshift.eval.compare import (auroc_table, drop_table, hb0_verdict, hb_verdict, per_defect_auroc,
                                     recovery_table, summary_frame)
from lightshift.journal import SCORE_COLUMNS

CONDS = ["reference", "gamma_2.5", "color_temp_0.25", "shading_0.6"]


def _frame(sep: dict, cats=("a", "b"), n=20, seed=0):
    """Scores synthétiques : défauts = normales + sep[condition] ; sep fixe donc l'AUROC visée."""
    rg = np.random.default_rng(seed)
    rw = []
    for c in cats:
        for cd in CONDS:
            for i in range(n):
                for lb, dt in ((0, "good"), (1, "crack")):
                    rw.append({"category": c, "condition": cd, "method": "m", "seed": 0,
                               "image_id": f"{c}/test/{dt}/{i:03d}", "role": "test", "label": lb,
                               "score": float(rg.normal() + lb * sep[cd])})
    return pd.DataFrame(rw, columns=SCORE_COLUMNS)


def test_auroc_and_drop_tables():
    f = _frame({"reference": 4, "gamma_2.5": 0, "color_temp_0.25": 4, "shading_0.6": 4})
    t = auroc_table(f)
    assert len(t) == 8 and set(t["family"]) == {"reference", "gamma", "color_temp", "shading"}
    d = drop_table(f)
    assert len(d) == 6 and (d.loc[d["family"] == "gamma", "drop"] > 30).all()


def test_hb_retained_when_drops_shrink_and_reference_holds():
    rf = _frame({"reference": 4, "gamma_2.5": 0.5, "color_temp_0.25": 0.5, "shading_0.6": 0.5})
    cd = _frame({"reference": 4, "gamma_2.5": 3, "color_temp_0.25": 3, "shading_0.6": 3}, seed=1)
    v = hb_verdict(rf, cd)
    assert v["reduction"] >= 0.3 and v["holds_guard"] and v["retained"]


def test_hb_guard_blocks_a_weaker_reference():
    rf = _frame({"reference": 4, "gamma_2.5": 0.5, "color_temp_0.25": 0.5, "shading_0.6": 0.5})
    cd = _frame({"reference": 1, "gamma_2.5": 1, "color_temp_0.25": 1, "shading_0.6": 1}, seed=1)
    v = hb_verdict(rf, cd)
    assert v["holds_hb"] and not v["holds_guard"] and not v["retained"]


def test_runs_on_different_images_are_refused():
    a = _frame({c: 2 for c in CONDS})
    with pytest.raises(ValueError, match="mêmes images"):
        hb_verdict(a, a[a["category"] == "a"])


def test_hb0_recovery_by_family():
    va = _frame({"reference": 4, "gamma_2.5": 0.5, "color_temp_0.25": 0.5, "shading_0.6": 0.5})
    b0 = _frame({"reference": 4, "gamma_2.5": 4, "color_temp_0.25": 4, "shading_0.6": 0.5}, seed=2)
    rt = recovery_table(va, b0)
    assert set(rt["family"]) == {"gamma", "color_temp", "shading"}
    v = hb0_verdict(va, b0)
    assert v["recovery_global"] > 0.8 and abs(v["recovery_shading"]) < 0.25 and v["holds"]
    assert v["n_global"] == 4 and v["n_shading"] == 2


def test_hb0_ignores_pairs_without_a_drop():
    va = _frame({c: 4 for c in CONDS})
    v = hb0_verdict(va, va)
    assert v["n_global"] == 0 and np.isnan(v["recovery_global"]) and not v["holds"]


def test_per_defect_auroc_and_summary():
    f = _frame({c: 4 for c in CONDS})
    pd_ = per_defect_auroc(f)
    assert list(pd_["defect"]) == ["crack", "crack"] and (pd_["auroc"] > 95).all()
    s = summary_frame(hb={"retained": True, "reduction": 0.4, "rho": {"a": 1}})
    assert set(s["key"]) == {"retained", "reduction"}

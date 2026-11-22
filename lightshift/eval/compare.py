"""Comparaison de deux runs sur les mêmes images : règles H-B (backbone) et H-B0 (prétraitement).

Les règles sont celles consignées dans docs/hypotheses.md avant toute mesure (2026-11-16 et
2026-11-22). Toutes les AUROC sont en points de pourcentage, calculées sur le rôle « test ».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lightshift.eval.metrics import image_auroc
from lightshift.eval.pilot import parse_condition

GLOBAL_FAMILIES = ("gamma", "brightness", "contrast", "color_temp")


def auroc_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (catégorie, condition) du test : famille et AUROC image en %."""
    rw = []
    for (cat, cd), g in scores[scores["role"] == "test"].groupby(["category", "condition"], sort=True):
        rw.append({"category": cat, "condition": cd, "family": parse_condition(cd)[0],
                   "auroc": 100 * image_auroc(g["score"].to_numpy(dtype=float), g["label"].to_numpy())})
    return pd.DataFrame(rw, columns=["category", "condition", "family", "auroc"])


def drop_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Conditions décalées avec leur chute d'AUROC : AUROC(référence) − AUROC(condition)."""
    t = auroc_table(scores)
    rf = t[t["condition"] == "reference"].set_index("category")["auroc"]
    sh = t[t["condition"] != "reference"].copy()
    sh["ref_auroc"] = sh["category"].map(rf)
    sh["drop"] = sh["ref_auroc"] - sh["auroc"]
    return sh.reset_index(drop=True)


def _same_images(a: pd.DataFrame, b: pd.DataFrame) -> None:
    k = ["category", "condition", "image_id", "role"]
    if not a[k].sort_values(k).reset_index(drop=True).equals(b[k].sort_values(k).reset_index(drop=True)):
        raise ValueError("Les deux runs ne portent pas sur les mêmes images et conditions")


def hb_verdict(ref: pd.DataFrame, cand: pd.DataFrame) -> dict:
    """H-B : DINOv2 (cand) contre WideResNet-50 (ref).

    Retenu si la chute médiane d'AUROC sous décalage baisse d'au moins 30 % et si l'AUROC médiane
    de référence (sur les catégories) ne perd pas plus de 2 points.
    """
    _same_images(ref, cand)
    dr, dc = drop_table(ref), drop_table(cand)
    mr, mc = float(dr["drop"].median()), float(dc["drop"].median())
    rr = float(dr.groupby("category")["ref_auroc"].first().median())
    rc = float(dc.groupby("category")["ref_auroc"].first().median())
    red = 1 - mc / mr if mr > 0 else float("nan")
    o = {"median_drop_ref": mr, "median_drop_cand": mc, "reduction": red,
         "ref_auroc_ref": rr, "ref_auroc_cand": rc, "ref_auroc_gap": rc - rr,
         "n_pairs": len(dr)}
    o["holds_hb"] = bool(red >= 0.3)
    o["holds_guard"] = bool(rc - rr >= -2)
    o["retained"] = o["holds_hb"] and o["holds_guard"]
    return o


def recovery_table(vanilla: pd.DataFrame, b0: pd.DataFrame, min_drop: float = 1.0) -> pd.DataFrame:
    """Part récupérée par B0 sur les couples où vanilla perd plus de `min_drop` points.

    (AUROC(B0, condition) − AUROC(vanilla, condition)) / (AUROC(vanilla, référence) − AUROC(vanilla, condition)).
    """
    _same_images(vanilla, b0)
    dv = drop_table(vanilla)
    tb = auroc_table(b0).set_index(["category", "condition"])["auroc"].rename("b0_auroc")
    m = dv.join(tb, on=["category", "condition"])
    m = m[m["drop"] > min_drop].copy()
    m["recovery"] = (m["b0_auroc"] - m["auroc"]) / m["drop"]
    return m.reset_index(drop=True)


def hb0_verdict(vanilla: pd.DataFrame, b0: pd.DataFrame) -> dict:
    """H-B0 : part récupérée médiane ≥ 0,5 sur les familles globales, < 0,25 sur l'ombrage."""
    rt = recovery_table(vanilla, b0)
    gl = rt[rt["family"].isin(GLOBAL_FAMILIES)]["recovery"]
    sh = rt[rt["family"] == "shading"]["recovery"]
    md = lambda x: float(x.median()) if len(x) else float("nan")  # noqa: E731
    tv, tb = auroc_table(vanilla), auroc_table(b0)
    rv = float(tv[tv["condition"] == "reference"]["auroc"].median())
    rb = float(tb[tb["condition"] == "reference"]["auroc"].median())
    o = {"recovery_global": md(gl), "n_global": int(len(gl)), "recovery_shading": md(sh),
         "n_shading": int(len(sh)), "ref_auroc_vanilla": rv, "ref_auroc_b0": rb}
    o["holds_global"] = bool(o["recovery_global"] >= 0.5)
    o["holds_shading"] = bool(o["recovery_shading"] < 0.25)
    o["holds"] = o["holds_global"] and o["holds_shading"]
    return o


def per_defect_auroc(scores: pd.DataFrame, condition: str = "reference") -> pd.DataFrame:
    """AUROC par type de défaut (normales du test contre ce seul type), sous une condition."""
    t = scores[(scores["role"] == "test") & (scores["condition"] == condition)].copy()
    t["defect"] = t["image_id"].str.split("/").str[2]
    rw = []
    for cat, g in t.groupby("category", sort=True):
        ok = g[g["defect"] == "good"]
        for dt, d in g[g["defect"] != "good"].groupby("defect", sort=True):
            u = pd.concat([ok, d])
            rw.append({"category": cat, "defect": dt, "n": len(d),
                       "auroc": 100 * image_auroc(u["score"].to_numpy(dtype=float), u["label"].to_numpy())})
    return pd.DataFrame(rw, columns=["category", "defect", "n", "auroc"])


def summary_frame(**verdicts: dict) -> pd.DataFrame:
    """Verdicts en une table lisible, une ligne par clé numérique ou booléenne."""
    rw = [{"rule": n, "key": k, "value": v} for n, d in verdicts.items() for k, v in d.items()
          if isinstance(v, (bool, int, float, np.floating))]
    return pd.DataFrame(rw)

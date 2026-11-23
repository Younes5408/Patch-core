"""Étage 2 du pilote : des tables d'un dossier de run aux tableaux et verdicts de QR1 et QR2."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from lightshift.data.shifts import TEST_PARAMS, VALIDATION_PARAMS
from lightshift.eval.metrics import average_precision, best_f1, f1_at, fpr_at, image_auroc
from lightshift.eval.thresholds import conformal_threshold

TABLE_COLUMNS = ["category", "condition", "family", "param", "severity", "auroc", "auroc_low",
                 "auroc_high", "ap", "threshold", "f1_source", "f1_low", "f1_high", "fpr_source", "best_f1"]


def parse_condition(name: str) -> tuple[str, float]:
    """« color_temp_0.2 » donne (« color_temp », 0.2) ; la référence donne (« reference », 0.0)."""
    if name == "reference":
        return "reference", 0.0
    f, p = name.rsplit("_", 1)
    return f, float(p)


def severity(name: str) -> int:
    """0 pour la référence, sinon le rang (à partir de 1) du paramètre dans sa table de sévérités."""
    f, p = parse_condition(name)
    if f == "reference":
        return 0
    for tb in (TEST_PARAMS, VALIDATION_PARAMS):
        for rk, v in enumerate(tb.get(f, ()), start=1):
            if np.isclose(v, p):
                return rk
    raise ValueError(f"Condition inconnue : {name!r}")


def bootstrap_ci(scores, labels, metric: Callable, n_boot: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Intervalle par bootstrap percentile, tirage avec remise à l'intérieur de chaque classe."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels)
    rg = np.random.default_rng(seed)
    gs = [np.flatnonzero(y == v) for v in np.unique(y)]
    vs = np.empty(n_boot)
    for b in range(n_boot):
        ix = np.concatenate([rg.choice(g, size=g.size, replace=True) for g in gs])
        vs[b] = metric(s[ix], y[ix])
    tl = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(vs, [tl, 100 - tl])
    return float(lo), float(hi)


def condition_table(scores: pd.DataFrame, alpha: float = 0.1, n_boot: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Une ligne par (catégorie, condition) du test ; métriques en %, seuil source fixé sur la réserve."""
    rw = []
    for cat, gp in scores.groupby("category", sort=True):
        cb = gp[(gp["role"] == "calib") & (gp["condition"] == "reference")]["score"]
        if cb.empty:
            raise ValueError(f"Aucun score de calibration de référence pour la catégorie {cat}")
        th = conformal_threshold(cb.to_numpy(), alpha)
        for cnd, pt in gp[gp["role"] == "test"].groupby("condition", sort=False):
            s, y = pt["score"].to_numpy(dtype=float), pt["label"].to_numpy()
            f, p = parse_condition(cnd)
            alo, ahi = bootstrap_ci(s, y, image_auroc, n_boot, seed)
            flo, fhi = bootstrap_ci(s, y, lambda a, b: f1_at(a, b, th), n_boot, seed)
            rw.append({
                "category": cat, "condition": cnd, "family": f, "param": p,
                "severity": severity(cnd), "auroc": 100 * image_auroc(s, y),
                "auroc_low": 100 * alo, "auroc_high": 100 * ahi,
                "ap": 100 * average_precision(s, y), "threshold": th,
                "f1_source": 100 * f1_at(s, y, th), "f1_low": 100 * flo,
                "f1_high": 100 * fhi, "fpr_source": 100 * fpr_at(s, y, th),
                "best_f1": 100 * best_f1(s, y)[0],
            })
    return pd.DataFrame(rw, columns=TABLE_COLUMNS)


def drift_table(stats: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """Dérive = moyenne sur les canaux de |μ − μ_ref| / max(σ_ref, eps), par catégorie et représentation."""
    ks = ["category", "representation", "channel"]
    rf = stats[stats["condition"] == "reference"].set_index(ks)[["mean", "std"]]
    mg = stats.join(rf, on=ks, rsuffix="_ref")
    mg["gap"] = (mg["mean"] - mg["mean_ref"]).abs() / mg["std_ref"].clip(lower=eps)
    o = mg.groupby(["category", "condition", "representation"], sort=False)["gap"].mean()
    return o.rename("drift").reset_index()


def qr1_verdict(table: pd.DataFrame, drift: pd.DataFrame, representation: str = "patch") -> dict:
    """ρ de Spearman dérive / AUROC par catégorie sur les conditions décalées ; tenue si médiane ≤ −0,7."""
    from scipy.stats import spearmanr

    sh = table[table["condition"] != "reference"]
    mg = sh.merge(drift[drift["representation"] == representation], on=["category", "condition"])
    rho, ex = {}, []
    for cat, gp in mg.groupby("category", sort=True):
        if gp["auroc"].nunique() < 2 or gp["drift"].nunique() < 2:
            ex.append(cat)
            continue
        rho[cat] = float(spearmanr(gp["drift"], gp["auroc"]).statistic)
    md = float(np.median(list(rho.values()))) if rho else float("nan")
    return {"rho": rho, "excluded": ex, "median": md, "holds": bool(md <= -0.7)}


def _drops(table: pd.DataFrame, rank: int) -> pd.DataFrame:
    """Chutes par (catégorie, famille) entre la référence et la sévérité donnée."""
    rf = table[table["condition"] == "reference"].set_index("category")
    sh = table[(table["severity"] == rank) & (table["condition"] != "reference")].copy()
    sh["auroc_drop"] = sh["category"].map(rf["auroc"]) - sh["auroc"]
    sh["f1_drop"] = sh["category"].map(rf["f1_source"]) - sh["f1_source"]
    if "fpr_source" in sh:
        sh["fpr_rise"] = sh["fpr_source"] - sh["category"].map(rf["fpr_source"])
    return sh


def qr2_verdict(table: pd.DataFrame) -> dict:
    """QR2 à sévérité 2 : médianes des chutes d'AUROC et de F1 au seuil source, et part récupérée."""
    pr = _drops(table, 2)
    dp = pr[pr["f1_drop"] > 1]
    rc = (dp["best_f1"] - dp["f1_source"]) / dp["f1_drop"]
    o = {
        "n_pairs": len(pr), "n_recovery": len(dp),
        "auroc_drop": float(pr["auroc_drop"].median()), "f1_drop": float(pr["f1_drop"].median()),
        "recovery": float(rc.median()) if len(dp) else float("nan"),
        # mesure ajoutée le 2026-11-23, hors règle QR2
        "fpr_rise": float(pr["fpr_rise"].median()),
    }
    o["holds_auroc"] = bool(o["auroc_drop"] < 5)
    o["holds_f1"] = bool(o["f1_drop"] > 20)
    o["holds_recovery"] = bool(o["recovery"] >= 0.5)
    o["holds"] = o["holds_auroc"] and o["holds_f1"] and o["holds_recovery"]
    # QR2-FPR, hypothèse secondaire du 2026-11-23 : QR2 n'en dépend pas
    o["holds_fpr"] = bool(o["fpr_rise"] > 20)
    o["holds_qr2_fpr"] = o["holds_auroc"] and o["holds_fpr"]
    return o


def phase_a_verdict(table: pd.DataFrame) -> dict:
    """Phase A à la sévérité de validation 2, médianes par famille.

    `degraded` : règle d'origine (chute de F1 au seuil source > 10 points).
    `degraded_fpr` : règle adoptée le 2026-11-23 (hausse du FPR au seuil source > 20 points).
    """
    pr = _drops(table, 2)
    gp = pr.groupby("family", sort=False)
    fd = {f: float(g["f1_drop"].median()) for f, g in gp}
    fr = {f: float(g["fpr_rise"].median()) for f, g in gp}
    return {"f1_drop": fd, "degraded": any(v > 10 for v in fd.values()),
            "fpr_rise": fr, "degraded_fpr": any(v > 20 for v in fr.values())}

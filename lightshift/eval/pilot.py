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
    family, param = name.rsplit("_", 1)
    return family, float(param)


def severity(name: str) -> int:
    """0 pour la référence, sinon le rang (à partir de 1) du paramètre dans sa table de sévérités."""
    family, param = parse_condition(name)
    if family == "reference":
        return 0
    for table in (TEST_PARAMS, VALIDATION_PARAMS):
        for rank, value in enumerate(table.get(family, ()), start=1):
            if np.isclose(value, param):
                return rank
    raise ValueError(f"Condition inconnue : {name!r}")


def bootstrap_ci(scores, labels, metric: Callable, n_boot: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Intervalle par bootstrap percentile, tirage avec remise à l'intérieur de chaque classe."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    values = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=g.size, replace=True) for g in groups])
        values[b] = metric(scores[idx], labels[idx])
    tail = 100 * (1 - level) / 2
    low, high = np.nanpercentile(values, [tail, 100 - tail])
    return float(low), float(high)


def condition_table(scores: pd.DataFrame, alpha: float = 0.1, n_boot: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Une ligne par (catégorie, condition) du test ; métriques en %, seuil source fixé sur la réserve."""
    rows = []
    for category, group in scores.groupby("category", sort=True):
        calib = group[(group["role"] == "calib") & (group["condition"] == "reference")]["score"]
        if calib.empty:
            raise ValueError(f"Aucun score de calibration de référence pour la catégorie {category}")
        threshold = conformal_threshold(calib.to_numpy(), alpha)
        test = group[group["role"] == "test"]
        for condition, part in test.groupby("condition", sort=False):
            s, y = part["score"].to_numpy(dtype=float), part["label"].to_numpy()
            family, param = parse_condition(condition)
            auroc_low, auroc_high = bootstrap_ci(s, y, image_auroc, n_boot, seed)
            f1_low, f1_high = bootstrap_ci(s, y, lambda a, b: f1_at(a, b, threshold), n_boot, seed)
            rows.append({
                "category": category, "condition": condition, "family": family, "param": param,
                "severity": severity(condition), "auroc": 100 * image_auroc(s, y),
                "auroc_low": 100 * auroc_low, "auroc_high": 100 * auroc_high,
                "ap": 100 * average_precision(s, y), "threshold": threshold,
                "f1_source": 100 * f1_at(s, y, threshold), "f1_low": 100 * f1_low,
                "f1_high": 100 * f1_high, "fpr_source": 100 * fpr_at(s, y, threshold),
                "best_f1": 100 * best_f1(s, y)[0],
            })
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def drift_table(stats: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """Dérive = moyenne sur les canaux de |μ − μ_ref| / max(σ_ref, eps), par catégorie et représentation."""
    keys = ["category", "representation", "channel"]
    ref = stats[stats["condition"] == "reference"].set_index(keys)[["mean", "std"]]
    merged = stats.join(ref, on=keys, rsuffix="_ref")
    merged["gap"] = (merged["mean"] - merged["mean_ref"]).abs() / merged["std_ref"].clip(lower=eps)
    out = merged.groupby(["category", "condition", "representation"], sort=False)["gap"].mean()
    return out.rename("drift").reset_index()


def qr1_verdict(table: pd.DataFrame, drift: pd.DataFrame, representation: str = "patch") -> dict:
    """ρ de Spearman dérive / AUROC par catégorie sur les conditions décalées ; tenue si médiane ≤ −0,7."""
    from scipy.stats import spearmanr

    shifted = table[table["condition"] != "reference"]
    d = drift[drift["representation"] == representation]
    merged = shifted.merge(d, on=["category", "condition"])
    rho, excluded = {}, []
    for category, group in merged.groupby("category", sort=True):
        if group["auroc"].nunique() < 2 or group["drift"].nunique() < 2:
            excluded.append(category)
            continue
        rho[category] = float(spearmanr(group["drift"], group["auroc"]).statistic)
    median = float(np.median(list(rho.values()))) if rho else float("nan")
    return {"rho": rho, "excluded": excluded, "median": median, "holds": bool(median <= -0.7)}


def _drops(table: pd.DataFrame, rank: int) -> pd.DataFrame:
    """Chutes par (catégorie, famille) entre la référence et la sévérité donnée."""
    ref = table[table["condition"] == "reference"].set_index("category")
    shifted = table[(table["severity"] == rank) & (table["condition"] != "reference")].copy()
    shifted["auroc_drop"] = shifted["category"].map(ref["auroc"]) - shifted["auroc"]
    shifted["f1_drop"] = shifted["category"].map(ref["f1_source"]) - shifted["f1_source"]
    return shifted


def qr2_verdict(table: pd.DataFrame) -> dict:
    """QR2 à sévérité 2 : médianes des chutes d'AUROC et de F1 au seuil source, et part récupérée."""
    pairs = _drops(table, 2)
    dropped = pairs[pairs["f1_drop"] > 1]
    recovery = (dropped["best_f1"] - dropped["f1_source"]) / dropped["f1_drop"]
    out = {
        "n_pairs": len(pairs), "n_recovery": len(dropped),
        "auroc_drop": float(pairs["auroc_drop"].median()), "f1_drop": float(pairs["f1_drop"].median()),
        "recovery": float(recovery.median()) if len(dropped) else float("nan"),
    }
    out["holds_auroc"] = bool(out["auroc_drop"] < 5)
    out["holds_f1"] = bool(out["f1_drop"] > 20)
    out["holds_recovery"] = bool(out["recovery"] >= 0.5)
    out["holds"] = out["holds_auroc"] and out["holds_f1"] and out["holds_recovery"]
    return out


def phase_a_verdict(table: pd.DataFrame) -> dict:
    """Phase A : chute médiane de F1 au seuil source par famille, à la sévérité de validation 2."""
    pairs = _drops(table, 2)
    f1_drop = {family: float(group["f1_drop"].median()) for family, group in pairs.groupby("family", sort=False)}
    return {"f1_drop": f1_drop, "degraded": any(v > 10 for v in f1_drop.values())}

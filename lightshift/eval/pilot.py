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

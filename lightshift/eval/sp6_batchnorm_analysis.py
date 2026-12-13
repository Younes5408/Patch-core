"""Contrôle CPU et comparaison appariée des deux protocoles BatchNorm de SP6."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift.data.shifts import conditions_for
from lightshift.eval.metrics import image_auroc
from lightshift.eval.sp3 import bootstrap_auroc
from lightshift.eval.sp5 import DINO_CATEGORIES
from lightshift.eval.thresholds import conformal_threshold


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_config(category, cfg, reference, adapter_ids, bank_size):
    expected = dict(category=category, seed=0, draw=0, n_target=20, source_bn="reference",
                    backbone="wide_resnet50_2_IMAGENET1K_V1", coreset_fraction=0.1,
                    method="batchnorm_matched", bank_vectors=bank_size)
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Configuration incorrecte pour {category}")
    target, held, bank = (cfg[key] for key in ("adaptation_ids", "threshold_ids", "bank_ids"))
    reserve = set(reference.loc[reference.role == "calib", "image_id"])
    test = set(reference.loc[reference.role == "test", "image_id"])
    if (len(target) != 20 or len(held) != 30 or len(reserve) != 50
            or set(target) != set(adapter_ids) or set(target + held) != reserve
            or len(set(bank)) != len(bank) or int(len(bank) * 784 * 0.1) != bank_size
            or set(bank) & (test | reserve) or reserve & test):
        raise ValueError(f"Découpage non conforme à SP3 pour {category}")
    return set(held)


def comparison(category, reference, historical, matched, cfg, adapter_ids, bank_size):
    """Les trois témoins SP3 utilisent les 30 mêmes normales et toutes les pièces de test."""
    held = _check_config(category, cfg, reference, adapter_ids, bank_size)
    for data, name in [(historical, "batchnorm"), (matched, "batchnorm_matched")]:
        if (set(data.method) != {name} or set(data.n_target) != {20} or set(data.draw) != {0}
                or set(data.loc[data.role == "calib", "image_id"]) != held):
            raise ValueError(f"Échantillon incompatible pour {category}/{name}")
    ref = reference[(reference.role == "test") | reference.image_id.isin(held)]
    combined = pd.concat([ref, historical, matched], ignore_index=True)
    conditions = {c.name for c in conditions_for("test")}
    if (set(combined.category) != {category} or set(combined.seed) != {0}
            or set(combined.condition) != conditions or set(combined.role) != {"calib", "test"}
            or combined.duplicated(["method", "condition", "image_id"]).any()):
        raise ValueError(f"Grille invalide pour {category}")
    grid = combined.pivot(index=["role", "condition", "image_id", "label"], columns="method",
                          values="score")
    methods = {"vanilla", "b2a", "b2b", "batchnorm", "batchnorm_matched"}
    if set(grid.columns) != methods or not np.isfinite(grid.to_numpy()).all():
        raise ValueError(f"Scores non appariés ou non finis pour {category}")
    calibration = grid.xs("calib", level="role")
    if (len(calibration) != 30 * len(conditions)
            or set(calibration.index.get_level_values("label")) != {0}):
        raise ValueError(f"Calibration invalide pour {category}")
    limits = calibration.xs("reference", level="condition").apply(
        lambda col: conformal_threshold(col.to_numpy(), 0.1))
    test = grid.xs("test", level="role")
    cohort = test.xs("reference", level="condition").index
    if len(test) != len(cohort) * len(conditions):
        raise ValueError(f"Test incomplet pour {category}")
    rows = []
    for condition, group in test.groupby(level="condition"):
        labels = group.index.get_level_values("label").to_numpy()
        if set(labels) != {0, 1} or not group.index.droplevel("condition").equals(cohort):
            raise ValueError(f"Pièces de test incohérentes pour {category}/{condition}")
        vanilla = group.vanilla.to_numpy()
        paired = bootstrap_auroc(vanilla, labels)
        for method, values in group.items():
            predicted = values.to_numpy() > limits[method]
            tp = int(predicted[labels == 1].sum())
            fp = int(predicted[labels == 0].sum())
            lo, hi = np.percentile(100 * (bootstrap_auroc(values.to_numpy(), labels) - paired),
                                   [2.5, 97.5])
            auc = 100 * image_auroc(values, labels)
            rows.append(dict(category=category, method=method, condition=condition, n_calib=30,
                             auroc=auc, delta_vs_vanilla=auc - 100 * image_auroc(vanilla, labels),
                             delta_low=lo, delta_high=hi, threshold=limits[method],
                             fpr=predicted[labels == 0].mean(), tpr=predicted[labels == 1].mean(),
                             tp=tp, fp=fp, tn=int((labels == 0).sum()) - fp,
                             fn=int((labels == 1).sum()) - tp))
    return pd.DataFrame(rows)


def analyze(results, matched_root):
    source, = (results / "sp3_wrn_kaggle_v1").rglob("scores.parquet")
    sizes = pd.read_json(source.parent / "pixel_metrics.json")
    tables = []
    for category in DINO_CATEGORIES:
        reference = pd.read_parquet(source, filters=[("category", "=", category),
                                    ("seed", "=", 0), ("method", "in", ["vanilla", "b2a", "b2b"])])
        reference = reference[(reference.method != "b2a")
                              | ((reference.n_target == 20) & (reference.draw == 0))]
        draws = _json(source.parent / f"{category}_draws.json")
        draw, = (d for d in draws if d["n_target"] == 20 and d["draw"] == 0)
        size, = sizes.loc[(sizes.category == category) & (sizes.method == "vanilla"),
                          "bank_size"].unique()
        historical = pd.read_parquet(results / f"sp6_batchnorm_{category}" / "scores.parquet")
        directory = matched_root / category
        tables.append(comparison(category, reference, historical,
                                 pd.read_parquet(directory / "scores.parquet"),
                                 _json(directory / "config.json"), draw["ids"], int(size)))
    table = pd.concat(tables, ignore_index=True)
    # Vérifier la reproduction de la précédente analyse jusque dans les seuils de décision.
    previous = pd.read_csv(results / "analyse_batchnorm_sp6" / "comparaison.csv")
    repeated = table.loc[table.method != "batchnorm_matched", previous.columns]
    keys = ["category", "method", "condition"]
    pd.testing.assert_frame_equal(repeated.sort_values(keys, ignore_index=True),
                                  previous.sort_values(keys, ignore_index=True), check_dtype=False)
    return table.sort_values(keys, ignore_index=True)


def summarize(table):
    tagged = table.assign(reference=table.condition == "reference")
    groups = tagged.groupby(["reference", "method"])
    summary = groups[["auroc", "delta_vs_vanilla", "fpr", "tpr"]].mean()
    summary = summary.join(groups[["tp", "fp", "tn", "fn"]].sum())
    summary["pooled_precision"] = summary.tp / (summary.tp + summary.fp)
    summary["pooled_recall"] = summary.tp / (summary.tp + summary.fn)
    summary["pooled_fpr"] = summary.fp / (summary.tn + summary.fp)
    return summary.reset_index()


def _paired_metrics(scores, labels, threshold, w0, w1):
    """Poids de bootstrap identiques pour tous les éclairages d'une même pièce."""
    good, bad = scores[labels == 0], scores[labels == 1]
    # AUROC = moyenne de la victoire de chaque paire (défaut, normale), demi-point à égalité.
    gap = bad[:, None, :] - good[None, :, :]
    wins = ((gap > 0) + 0.5 * (gap == 0)).mean(axis=2)
    auroc = ((w1 @ wins) * w0).sum(axis=1)
    fpr = w0 @ (good > threshold).mean(axis=1)
    tpr = w1 @ (bad > threshold).mean(axis=1)
    return 100 * np.column_stack([auroc, fpr, tpr])


def bank_effect(results, matched_root, table, n_boot=1000):
    """Écart moyen en points entre BN appariée et BN historique à seuils calibrés fixes."""
    rng = np.random.default_rng(0)
    records = []
    for category in DINO_CATEGORIES:
        limits = table[table.category == category].groupby("method").threshold.first()
        paths = [results / f"sp6_batchnorm_{category}", matched_root / category]
        data = pd.concat([pd.read_parquet(p / "scores.parquet") for p in paths])
        grid = data[data.role == "test"].pivot(index=["image_id", "label"],
                                               columns=["method", "condition"], values="score")
        labels = grid.index.get_level_values("label").to_numpy()
        weights = []
        for cls in (0, 1):
            n = int((labels == cls).sum())
            # Ligne 0 = estimation ponctuelle, lignes suivantes = tirages stratifiés.
            weights.append(np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), n_boot)]) / n)
        changes = []
        for ref in (False, True):
            metrics = []
            for method in ("batchnorm", "batchnorm_matched"):
                scores = grid[method]
                selected = scores.loc[:, (scores.columns == "reference") == ref]
                metrics.append(_paired_metrics(selected.to_numpy(), labels, limits[method], *weights))
            changes.append(metrics[1] - metrics[0])
        records.append(changes)
    rows = []
    for ref, values in zip((False, True), np.mean(records, axis=0), strict=True):
        for metric, draws in zip(("auroc", "fpr", "tpr"), values.T, strict=True):
            lo, hi = np.percentile(draws[1:], [2.5, 97.5])
            rows.append(dict(reference=ref, metric=metric, delta_points=draws[0],
                             low_points=lo, high_points=hi, n_boot=n_boot, seed=0))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--matched-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    matched_root = args.matched_root or args.results / "sp6_batchnorm_matched"
    table = analyze(args.results, matched_root)
    effect = bank_effect(args.results, matched_root, table)
    out = args.output or args.results / "analyse_batchnorm_matched_sp6"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "comparaison.csv", index=False)
    summary = summarize(table)
    summary.to_csv(out / "moyennes.csv", index=False)
    effect.to_csv(out / "effet_banque.csv", index=False)
    print(summary.to_string(index=False))
    print(effect.to_string(index=False))

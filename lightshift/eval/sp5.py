"""Confirmation des trois graines sur les scores de test appariés de vanilla et B2-b."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift.data.mvtec import CATEGORIES
from lightshift.data.shifts import conditions_for
from lightshift.eval.metrics import image_auroc
from lightshift.eval.sp3 import bootstrap_auroc


DINO_CATEGORIES = ("bottle", "carpet", "capsule", "cable", "leather", "wood")
KEY = ["category", "condition"]


def read_run(root, backbone, seed):
    name = "sp3_wrn" if (backbone, seed) == ("wrn50", 0) else f"sp5_{backbone}_s{seed}"
    run = root / (name + "_kaggle_v1")
    analysis = root / ("analyse_" + (run.name if name == "sp3_wrn" else name))
    path, = run.rglob("scores.parquet")
    scores = pd.read_parquet(path)
    cats = CATEGORIES if backbone == "wrn50" else DINO_CATEGORIES
    expected = pd.MultiIndex.from_product([cats, [c.name for c in conditions_for("test")]], names=KEY)
    methods = {"vanilla", "b2b"} if backbone != "wrn50" else {"vanilla", "b2a", "b2b", "b2c"}
    if set(scores.seed) != {seed} or set(scores.method) != methods or not np.isfinite(scores.score).all():
        raise ValueError(f"Scores ou métadonnées invalides dans {path}")
    test = scores[(scores.role == "test") & scores.method.isin(["vanilla", "b2b"])]
    wide = test.pivot(index=KEY + ["image_id", "label"], columns="method", values="score").sort_index()
    grid = wide.index.droplevel(["image_id", "label"]).unique()
    if wide.isna().any().any() or not grid.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Images ou conditions non appariées dans {path}")
    rates = pd.read_csv(analysis / "calibration_0.1.csv")
    target = rates[rates.method.isin(["vanilla", "b2b"]) & (rates.n_b3 == 20)]
    rates = target.pivot(index=KEY, columns="method", values=["fpr", "tpr"]).reindex(expected)
    if not np.isfinite(rates).all().all():
        raise ValueError(f"Taux incomplets dans {analysis}")
    rates.columns = ["_".join(key) + "_b3_n20" for key in rates.columns]
    rows = []
    for key, group in wide.groupby(level=KEY):
        labels = group.index.get_level_values("label").to_numpy()
        if set(labels) != {0, 1}:
            raise ValueError(f"Classe absente pour {key}")
        vanilla, b2b = group.vanilla.to_numpy(), group.b2b.to_numpy()
        base, adapted = 100 * image_auroc(vanilla, labels), 100 * image_auroc(b2b, labels)
        delta = 100 * (bootstrap_auroc(b2b, labels) - bootstrap_auroc(vanilla, labels))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rows.append(dict(category=key[0], condition=key[1], backbone=backbone, seed=seed,
                         auroc_vanilla=base, auroc_b2b=adapted, delta_auroc=adapted-base,
                         delta_low=lo, delta_high=hi, **rates.loc[key].to_dict()))
    return pd.DataFrame(rows), wide.index


def summarize(root, output=None):
    rows = []
    common = None
    for backbone in ("wrn50", "dinov2_vits14"):
        reference = None
        for seed in range(3):
            table, images = read_run(root, backbone, seed)
            subset = images[images.get_level_values("category").isin(DINO_CATEGORIES)]
            if reference is not None and not reference.equals(images):
                raise ValueError(f"Images différentes entre graines pour {backbone}")
            if common is not None and not common.equals(subset):
                raise ValueError("Images différentes sur les six catégories communes")
            reference, common = images, subset
            rows.append(table)
    detail = pd.concat(rows, ignore_index=True)
    out = output if output is not None else root / "analyse_sp5_confirmation"
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "comparaisons_appariees.csv", index=False)
    shifted = detail[detail.condition != "reference"]
    metrics = ["auroc_vanilla", "auroc_b2b", "delta_auroc", "fpr_vanilla_b3_n20",
               "fpr_b2b_b3_n20", "tpr_vanilla_b3_n20", "tpr_b2b_b3_n20"]
    scopes = pd.concat([shifted.assign(scope="perimetre_complet"),
                        shifted[shifted.category.isin(DINO_CATEGORIES)].assign(scope="six_communes")])
    averages = scopes.groupby(["scope", "backbone", "seed"])[metrics].mean()
    averages.to_csv(out / "par_graine.csv")
    averages.groupby(level=["scope", "backbone"]).std().to_csv(out / "ecarts_types_entre_graines.csv")
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summarize(args.results, args.output)


if __name__ == "__main__":
    main()

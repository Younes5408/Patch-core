"""Valide les six expériences et compare les scores image sur les mêmes pièces."""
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


def compare(results, output=None):
    source, = (results/"sp3_wrn_kaggle_v1").rglob("scores.parquet")
    reference = pd.read_parquet(source, filters=[("method", "in", ["vanilla", "b2b"]),
                                                  ("category", "in", list(DINO_CATEGORIES))])
    conditions = {c.name for c in conditions_for("test")}
    rows = []
    for cat in DINO_CATEGORIES:
        path, = (results/"efficientad_sp6"/cat).rglob("scores.parquet")
        cfg = json.loads((path.parent/"config.json").read_text())
        if (cfg["category"],cfg["seed"],cfg["steps"],cfg["model"],cfg["anomalib"]) != (
                cat,0,70000,"small","2.1.0"):
            raise ValueError(f"Configuration inattendue pour {cat}")
        eff = pd.read_parquet(path)
        ref = reference[reference.category == cat]
        calib = set(ref.loc[ref.role == "calib", "image_id"])
        normal, threshold, train = (set(cfg[k]) for k in ("map_norm_ids","threshold_ids","train_ids"))
        test = set(ref.loc[ref.role == "test", "image_id"])
        if (normal | threshold != calib or normal & threshold or train & (calib | test) or calib & test
                or len(normal) != 25 or len(threshold) != 25 or not train
                or any(len(cfg[key]) != len(set(cfg[key]))
                       for key in ("map_norm_ids","threshold_ids","train_ids"))):
            raise ValueError(f"Découpage contaminé pour {cat}")
        if set(eff.method) != {"efficientad"} or set(eff.category) != {cat} or set(eff.seed) != {0}:
            raise ValueError(f"Métadonnées incompatibles pour {cat}")
        refs = ref[(ref.role == "test") | ref.image_id.isin(threshold)]
        if (set(eff.role) != {"test","calib"} or set(eff.loc[eff.role == "calib", "label"]) != {0}
                or eff.duplicated(["condition","image_id"]).any()
                or len(eff) != (len(test)+len(threshold))*len(conditions)):
            raise ValueError(f"Grille de scores incomplète ou dupliquée pour {cat}")
        shared = pd.concat([eff, refs])
        grid = shared.pivot(index=["role","image_id","label","condition"],columns="method", values="score")
        if (set(grid.columns) != {"vanilla","b2b","efficientad"}
                or not np.isfinite(grid).all().all() or set(eff.condition) != conditions):
            raise ValueError(f"Scores non appariés pour {cat}")
        calibration = grid.xs("calib",level="role").xs("reference",level="condition")
        limits = calibration.apply(lambda x: conformal_threshold(x.to_numpy(), .1))
        for cond, group in grid.xs("test",level="role").groupby(level="condition"):
            labels = group.index.get_level_values("label").to_numpy()
            if set(labels) != {0,1} or len(labels) != len(test):
                raise ValueError(f"Échantillon de test incomplet pour {cat}/{cond}")
            base = bootstrap_auroc(group.vanilla.to_numpy(), labels)
            for method, scores in group.items():
                pred = scores.to_numpy() > limits[method]
                auc = 100*image_auroc(scores,labels)
                delta = 100*(bootstrap_auroc(scores.to_numpy(),labels)-base)
                lo, hi = np.percentile(delta,[2.5,97.5])
                rows.append(dict(category=cat,condition=cond,method=method,n_test=len(group),
                    n_calib=len(calibration),auroc=auc,delta_vs_vanilla=auc-100*image_auroc(group.vanilla,labels),
                    delta_low=lo,delta_high=hi,fpr=pred[labels==0].mean(),tpr=pred[labels==1].mean()))
    table=pd.DataFrame(rows)
    if len(table) != 6*16*3:
        raise ValueError("Grille SP6 incomplète")
    out=output or results/"analyse_efficientad_sp6"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out/"comparaison.csv",index=False)
    table.assign(reference=table.condition=="reference").groupby(["reference","method"])[
        ["auroc","delta_vs_vanilla","fpr","tpr"]].mean().to_csv(out/"moyennes.csv")
    return table


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--output", type=Path)
    args=parser.parse_args()
    compare(args.results, args.output)

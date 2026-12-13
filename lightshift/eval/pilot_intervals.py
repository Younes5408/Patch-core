"""IC des verdicts QR1 et QR2, par bootstrap apparié des images à catégorie fixée."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from lightshift.eval.pilot import drift_table, severity
from lightshift.eval.thresholds import conformal_threshold


def condition_metrics(scores, labels, weights, threshold):
    """Métriques pour tous les tirages, avec un seul tri des scores et gestion des ex æquo."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    pos = weights[:, order] * labels[order]
    neg = weights[:, order] - pos
    tp = pos.cumsum(axis=1)[:, ends]
    fp = neg.cumsum(axis=1)[:, ends]
    npos, nneg = tp[:, -1:], fp[:, -1:]
    # Même courbe réduite que sklearn. Les arrondis de l'AUROC affectent les rangs de QR1.
    auc = np.empty(len(weights))
    for i, (hits, false) in enumerate(zip(tp, fp)):
        present = np.diff(hits + false, prepend=0) != 0
        h, f = hits[present], false[present]
        if len(h) > 2:
            corners = np.r_[True, (np.diff(h, 2) != 0) | (np.diff(f, 2) != 0), True]
            h, f = h[corners], f[corners]
        auc[i] = np.trapezoid(np.r_[0., h/h[-1]], np.r_[0., f/f[-1]])
    oracle = (2*tp / (npos + tp + fp)).max(axis=1)
    detected = sorted_scores > threshold
    hits, false = pos[:, detected].sum(axis=1), neg[:, detected].sum(axis=1)
    return 100*auc, 200*hits/(npos[:, 0]+hits+false), 100*false/nneg[:, 0], 100*oracle


def summarize(run, seed=0, n_boot=1000):
    scores = pd.read_parquet(run / "scores.parquet")
    drift = drift_table(pd.read_parquet(run / "channel_stats.parquet")).query("representation == 'patch'")
    rng = np.random.default_rng(seed)
    correlations, differences = [], []
    for category, group in scores.groupby("category", sort=True):
        calib = group.query("role == 'calib' and condition == 'reference'")
        threshold = conformal_threshold(calib.score.to_numpy(), .1)
        grid = group.query("role == 'test'").pivot(index=["image_id","label"], columns="condition", values="score")
        if grid.isna().any().any():
            raise ValueError(f"Images non appariées pour {category}")
        labels = grid.index.get_level_values("label").to_numpy()
        weights = np.ones((n_boot + 1, len(labels)), dtype=int)
        for cls in (0, 1):
            mask = labels == cls
            n = mask.sum()
            weights[1:, mask] = rng.multinomial(n, np.full(n, 1/n), size=n_boot)
        metrics = {cond: condition_metrics(series.to_numpy(), labels, weights, threshold)
                   for cond, series in grid.items()}
        a0, f0, fp0, _ = metrics.pop("reference")
        auc = np.stack([m[0] for m in metrics.values()], axis=1)
        ranks = rankdata(auc, axis=1)
        gaps = drift[drift.category == category].set_index("condition").loc[list(metrics), "drift"]
        x = rankdata(gaps)
        x -= x.mean()
        ranks -= ranks.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(x)*np.linalg.norm(ranks, axis=1)
        correlations.append(np.divide(ranks @ x, denom, where=denom>0,
                                      out=np.full(n_boot+1, np.nan)))
        for cond, (a, f, fp, best) in metrics.items():
            if severity(cond) == 2:
                fall = f0-f
                rec = np.divide(best-f, fall, where=fall>1, out=np.full(n_boot+1, np.nan))
                differences.append([a0-a, fall, fp-fp0, rec])
    estimates = np.vstack([np.nanmedian(correlations, axis=0), np.nanmedian(differences, axis=0)])
    rows = []
    for name, values in zip(("rho_qr1", "chute_auroc", "chute_f1", "hausse_fpr", "recuperation_f1"), estimates):
        low, high = np.nanpercentile(values[1:], [2.5, 97.5])
        rows.append(dict(indicateur=name, estimation=values[0], ic95_bas=low, ic95_haut=high,
                         tirages_valides=np.isfinite(values[1:]).sum(), graine=seed))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.run).to_csv(args.output, index=False)

"""Analyse CPU des seuils SP3. Les taux exportés sont des proportions entre zéro et un."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift.data import mvtec
from lightshift.eval.metrics import image_auroc
from lightshift.eval.pilot import bootstrap_ci, severity
from lightshift.eval.thresholds import conformal_rank, conformal_threshold


@lru_cache(maxsize=256)
def _calibration_indices(size, n, repeats, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(size, size=n, replace=False) for _ in range(repeats)])


def calibration_table(scores, alpha=0.1, repeats=100, seed=0):
    """Moyenne par configuration sur des tirages de normales indépendantes du test et de B2."""
    scores = scores.copy()
    for key in ('n_target', 'draw'):
        if key not in scores:
            scores[key] = 0
    keys = ['category', 'seed', 'method', 'condition', 'n_target', 'draw']
    if scores.duplicated(keys + ['image_id']).any():
        raise ValueError('Identifiants dupliqués pour une configuration')
    calib = scores[scores.role == 'calib']
    if (calib.label != 0).any() or set(calib.image_id) & set(scores.loc[scores.role == 'test', 'image_id']):
        raise ValueError('Réserve de calibration contaminée')
    source = calib[(calib.condition == 'reference') & calib.method.isin(['vanilla', 'b2b'])]
    thresholds = source.groupby(['category', 'seed', 'method']).score.apply(
        lambda values: conformal_threshold(values, alpha))
    rows = []
    for key, group in scores.groupby(keys, sort=True):
        category, run_seed, method, _, n_b2, _ = key
        normals = group[group.role == 'calib'].sort_values('image_id').score.to_numpy()
        test = group[group.role == 'test']
        s, y = test.score.to_numpy(), test.label.to_numpy()
        fixed = thresholds[category, run_seed, 'b2b' if method == 'b2b' else 'vanilla']
        for n in (0, 1, 5, 10, 20, 50):
            if n > len(normals):
                continue
            rank = conformal_rank(n, alpha)
            count = repeats if n else 1
            defined = rank <= n if n else np.isfinite(fixed)
            fpr = tpr = f1 = np.nan
            if defined:
                thresholds_drawn = np.array([fixed])
                if n:
                    if not np.isfinite(normals).all():
                        raise ValueError("Scores de calibration non finis")
                    sample = normals[_calibration_indices(len(normals), n, repeats, seed)]
                    thresholds_drawn = np.partition(sample, rank-1, axis=1)[:,rank-1]
                negatives, positives = s[y == 0], s[y == 1]
                fp = (negatives[:,None] > thresholds_drawn).sum(axis=0)
                tp = (positives[:,None] > thresholds_drawn).sum(axis=0)
                if len(negatives):
                    fpr = fp.mean() / len(negatives)
                if len(positives):
                    tpr = tp.mean() / len(positives)
                    f1 = (2 * tp / (len(positives) + tp + fp)).mean()
            rows.append(dict(zip(keys, key), n_b3=n, n_total=n_b2+n, alpha=alpha,
                             repeats=count, defined=bool(defined),
                             fpr=fpr, tpr=tpr, missed_rate=1-tpr, f1=f1))
    return pd.DataFrame(rows)


def exchangeability_diagnostic(scores, repeats=100, seed=0):
    """Diagnostic étiqueté sur deux moitiés disjointes des normales de test vanilla."""
    normals = scores[(scores.method == 'vanilla') & (scores.role == 'test') & (scores.label == 0)]
    rows = []
    for (category, run_seed, condition), group in normals.groupby(['category', 'seed', 'condition']):
        if group.image_id.duplicated().any():
            raise ValueError('Identifiants normaux de test dupliqués')
        values = group.sort_values('image_id').score.to_numpy()
        n = len(values) // 2
        rng = np.random.default_rng(seed)
        for alpha in (0.1, 0.2):
            rates = []
            for _ in range(repeats):
                shuffled = rng.permutation(values)
                t = conformal_threshold(shuffled[:n], alpha)
                if np.isfinite(t):
                    rates.append((shuffled[n:] > t).mean())
            rows.append(dict(category=category, seed=run_seed, condition=condition, alpha=alpha,
                             n_calib=n, n_test=len(values)-n, defined=bool(rates),
                             diagnostic_fpr=np.mean(rates) if rates else np.nan))
    return pd.DataFrame(rows)


def reference_gaps(scores, alpha=0.1):
    """Écart entre normales de calibration et de test avant toute perturbation."""
    base = scores[(scores.method == 'vanilla') & (scores.condition == 'reference') & (scores.label == 0)]
    rows = []
    for (category, seed), group in base.groupby(['category', 'seed']):
        calib = group[group.role == 'calib'].score.to_numpy()
        test = group[group.role == 'test'].score.to_numpy()
        if not len(calib) or not len(test):
            raise ValueError(f'Normales manquantes en référence pour {category}')
        threshold = conformal_threshold(calib, alpha)
        fpr = lo = hi = np.nan
        if np.isfinite(threshold):
            fpr = (test > threshold).mean()
            lo, hi = bootstrap_ci(test, np.zeros(len(test)), lambda s, _: (s > threshold).mean(),
                                  n_boot=1000, seed=0)
        rows.append(dict(category=category, seed=seed, n_calib=len(calib), n_test=len(test),
                         threshold=threshold, median_gap=np.median(test)-np.median(calib),
                         fpr_source=fpr, fpr_low=lo, fpr_high=hi))
    return pd.DataFrame(rows)


@lru_cache(maxsize=16)
def _stratified_indices(n_normal, n_defect):
    """Les mêmes 1 000 tirages que bootstrap_ci, graine 0, réutilisables entre conditions."""
    rng = np.random.default_rng(0)
    counts = np.empty((1000, n_normal), dtype=np.int32)
    positives = np.empty((1000, n_defect), dtype=np.int32)
    for i in range(1000):
        counts[i] = np.bincount(rng.choice(n_normal, n_normal), minlength=n_normal)
        positives[i] = rng.choice(n_defect, n_defect)
    return counts, positives


def bootstrap_auroc(scores, labels):
    """AUROC par tirage stratifié sur deux classes, en proportion, avec demi-point pour les ex æquo."""
    normals, defects = scores[labels == 0], scores[labels == 1]
    counts, positives = _stratified_indices(len(normals), len(defects))
    order = np.argsort(normals)
    cumulative = np.pad(counts[:, order].cumsum(axis=1), ((0, 0), (1, 0)))
    left = np.searchsorted(normals[order], defects, side='left')
    right = np.searchsorted(normals[order], defects, side='right')
    wins = cumulative[:, left] + cumulative[:, right]
    return np.take_along_axis(wins, positives, axis=1).mean(axis=1) / (2 * len(normals))


def _auroc_interval(scores, labels):
    if not (labels == 0).any() or not (labels == 1).any():
        return np.nan, np.nan
    return np.percentile(bootstrap_auroc(scores, labels), [2.5, 97.5])


def image_table(scores, intervals=True):
    """AUROC image (en %) et IC percentile à 95 % pour chaque configuration et tirage B2."""
    test = scores[scores.role == 'test'].copy()
    for key in ('n_target', 'draw'):
        if key not in test:
            test[key] = 0
    groups = ['category', 'condition', 'method', 'seed', 'n_target', 'draw']
    records = []
    for key, group in test.groupby(groups):
        s, y = group.score.to_numpy(), group.label.to_numpy()
        row = dict(zip(groups, key), auroc=100 * image_auroc(s, y))
        if intervals:
            lo, hi = _auroc_interval(s, y)
            row.update(auroc_low=100 * lo, auroc_high=100 * hi)
        records.append(row)
    return pd.DataFrame(records)


def verdicts(scores, rates, images=None):
    """Section 8, graine unique ; réserver les verdicts aux expériences complètes."""
    from lightshift.data.mvtec import CATEGORIES
    from lightshift.data.shifts import conditions_for

    if images is None:
        images = image_table(scores, intervals=False)
    averaged = images.groupby(['category','condition','method','n_target']).auroc.mean().reset_index()
    conds = [c.name for c in conditions_for('test')]
    index = pd.MultiIndex.from_product([CATEGORIES, conds], names=['category', 'condition'])
    def values(method, n):
        rows = averaged[averaged.method == method]
        wanted = np.where(rows.category == 'toothbrush', min(n, 20), n)
        result = rows[rows.n_target == wanted].set_index(['category', 'condition']).auroc.reindex(index)
        if result.isna().any():
            raise ValueError(f'Grille incomplète pour {method}, n={n}')
        return result
    if scores.seed.nunique() != 1:
        raise ValueError('Une seule graine attendue par analyse SP3')
    vanilla = values('vanilla', 0)
    reference = vanilla.xs('reference', level='condition').reindex(index, level='category')
    loss = reference - vanilla
    shifted = index.get_level_values('condition') != 'reference'
    eligible = (index.get_level_values('condition').map(severity) == 2) & (loss > 1)
    report = {}
    for method, n in [('b2a', 20), ('b2b', 0), ('b2c', 20)]:
        gain = values(method, n) - vanilla
        recovery = (gain[eligible] / loss[eligible]).median()
        report[method] = dict(pairs=int(eligible.sum()), recovery=float(recovery) if eligible.any() else None,
                              holds=bool(recovery >= .5) if eligible.any() else None,
                              reference_loss=float(-gain[~shifted].mean()))
    gain20 = (values('b2a', 20) - vanilla)[shifted].mean()
    gain50 = (values('b2a', 50) - vanilla)[shifted].mean()
    report['qr4'] = dict(gain20=float(gain20), gain50=float(gain50),
                         holds=None if gain50 < .1 else bool(gain20 >= .95 * gain50))
    main = rates[(rates.method == 'vanilla') & (rates.n_b3 == 20) & (rates.alpha == .1)]
    fpr = main.set_index(['category','condition']).fpr.reindex(index)[shifted]
    if fpr.isna().any():
        raise ValueError('Calibration B3 à n=20 incomplète')
    per_category = fpr.groupby(level='category').mean()
    report['qr3_b3'] = dict(mean_fpr=float(per_category.mean()), per_category=per_category.to_dict(),
                            median_pair_fpr=float(fpr.median()), holds=bool(per_category.mean() <= .12))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    scores = pd.read_parquet(args.run_dir / 'scores.parquet')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference_gaps(scores).to_csv(args.output_dir / 'reference_gap.csv', index=False)
    images = image_table(scores)
    images.to_csv(args.output_dir / 'auroc_image.csv', index=False)
    for alpha in (0.1, 0.2):
        rates = calibration_table(scores, alpha=alpha)
        rates.to_csv(args.output_dir / f'calibration_{alpha}.csv', index=False)
        if alpha == 0.1 and 'b2c' in set(scores.method) and set(scores.category) == set(mvtec.CATEGORIES):
            result = verdicts(scores, rates, images)
            (args.output_dir / 'verdicts.json').write_text(json.dumps(result, indent=2, allow_nan=False),
                                                          encoding='utf-8')
    exchangeability_diagnostic(scores).to_csv(args.output_dir / 'diagnostic_test_normales.csv', index=False)


if __name__ == '__main__':
    main()

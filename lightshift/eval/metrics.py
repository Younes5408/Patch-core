"""Métriques image et pixel. Convention : une image est rejetée si score > seuil."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

NAN = float("nan")


def _arrays(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)


def _two_classes(labels: np.ndarray) -> bool:
    return labels.size > 0 and labels.min() != labels.max()


def image_auroc(scores, labels) -> float:
    scores, labels = _arrays(scores, labels)
    return float(roc_auc_score(labels, scores)) if _two_classes(labels) else NAN


def average_precision(scores, labels) -> float:
    scores, labels = _arrays(scores, labels)
    return float(average_precision_score(labels, scores)) if _two_classes(labels) else NAN


def f1_at(scores, labels, threshold: float) -> float:
    """F1 de la classe anormale au seuil donné ; NaN s'il n'y a aucune image anormale."""
    scores, labels = _arrays(scores, labels)
    if not (labels == 1).any():
        return NAN
    rejected = scores > threshold
    tp = int((rejected & (labels == 1)).sum())
    fp = int((rejected & (labels == 0)).sum())
    fn = int((~rejected & (labels == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn)


def fpr_at(scores, labels, threshold: float) -> float:
    """Part des images normales rejetées au seuil donné ; NaN s'il n'y a aucune image normale."""
    scores, labels = _arrays(scores, labels)
    normal = scores[labels == 0]
    return float((normal > threshold).mean()) if normal.size else NAN


def best_f1(scores, labels) -> tuple[float, float]:
    """Meilleur F1 sur tous les seuils et seuil correspondant (seuil oracle)."""
    scores, labels = _arrays(scores, labels)
    if not (labels == 1).any():
        return NAN, NAN
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    f1 = 2 * tp / (2 * tp + fp + (y.sum() - tp))
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    best = int(np.argmax(np.where(last_of_tie, f1, -1.0)))
    return float(f1[best]), float(np.nextafter(s[best], -np.inf))


def pixel_auroc(maps, masks) -> float:
    masks = np.asarray(masks, dtype=bool).ravel()
    if not _two_classes(masks):
        return NAN
    return float(roc_auc_score(masks, np.asarray(maps, dtype=float).ravel()))


def au_pro(maps, masks, fpr_limit: float = 0.3) -> float:
    """Aire normalisée sous la courbe PRO jusqu'à `fpr_limit`.

    PRO : recouvrement moyen des régions de défaut (composantes 8-connexes), chaque région
    pesant autant quelle que soit sa taille. NaN s'il n'y a aucune région ou aucun pixel normal.
    """
    maps = np.asarray(maps, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    region_weight = np.zeros(maps.shape)
    n_regions = 0
    for i, mask in enumerate(masks):
        labeled, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        n_regions += count
        for region in range(1, count + 1):
            pixels = labeled == region
            region_weight[i][pixels] = 1.0 / pixels.sum()
    n_normal = int((~masks).sum())
    if n_regions == 0 or n_normal == 0:
        return NAN
    order = np.argsort(-maps.ravel(), kind="stable")
    s = maps.ravel()[order]
    fpr = np.cumsum((~masks).ravel()[order]) / n_normal
    pro = np.cumsum(region_weight.ravel()[order]) / n_regions
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    fpr, pro = np.r_[0.0, fpr[last_of_tie]], np.r_[0.0, pro[last_of_tie]]
    cut = int(np.searchsorted(fpr, fpr_limit, side="right"))
    if cut < len(fpr):
        slope = (pro[cut] - pro[cut - 1]) / (fpr[cut] - fpr[cut - 1])
        at_limit = pro[cut - 1] + slope * (fpr_limit - fpr[cut - 1])
        fpr, pro = np.r_[fpr[:cut], fpr_limit], np.r_[pro[:cut], at_limit]
    area = float(np.sum((fpr[1:] - fpr[:-1]) * (pro[1:] + pro[:-1]) / 2))
    return area / fpr_limit

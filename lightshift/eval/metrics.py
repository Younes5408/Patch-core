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
    s, y = _arrays(scores, labels)
    return float(roc_auc_score(y, s)) if _two_classes(y) else NAN


def average_precision(scores, labels) -> float:
    s, y = _arrays(scores, labels)
    return float(average_precision_score(y, s)) if _two_classes(y) else NAN


def f1_at(scores, labels, threshold: float) -> float:
    """F1 de la classe anormale au seuil donné ; NaN s'il n'y a aucune image anormale."""
    s, y = _arrays(scores, labels)
    if not (y == 1).any():
        return NAN
    r = s > threshold
    tp = int((r & (y == 1)).sum())
    fp = int((r & (y == 0)).sum())
    fn = int((~r & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn)


def fpr_at(scores, labels, threshold: float) -> float:
    """Part des images normales rejetées au seuil donné ; NaN s'il n'y a aucune image normale."""
    s, y = _arrays(scores, labels)
    nm = s[y == 0]
    return float((nm > threshold).mean()) if nm.size else NAN


def best_f1(scores, labels) -> tuple[float, float]:
    """Meilleur F1 sur tous les seuils et seuil correspondant (seuil oracle)."""
    s, y = _arrays(scores, labels)
    if not (y == 1).any():
        return NAN, NAN
    od = np.argsort(-s, kind="stable")
    s, y = s[od], y[od]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    f1 = 2 * tp / (2 * tp + fp + (y.sum() - tp))
    lt = np.r_[s[1:] != s[:-1], True]
    bi = int(np.argmax(np.where(lt, f1, -1.0)))
    return float(f1[bi]), float(np.nextafter(s[bi], -np.inf))


def pixel_auroc(maps, masks) -> float:
    mk = np.asarray(masks, dtype=bool).ravel()
    if not _two_classes(mk):
        return NAN
    return float(roc_auc_score(mk, np.asarray(maps, dtype=float).ravel()))


def au_pro(maps, masks, fpr_limit: float = 0.3) -> float:
    """Aire normalisée sous la courbe PRO jusqu'à `fpr_limit`.

    PRO : recouvrement moyen des régions de défaut (composantes 8-connexes), chaque région
    pesant autant quelle que soit sa taille. NaN s'il n'y a aucune région ou aucun pixel normal.
    """
    mp = np.asarray(maps, dtype=float)
    mk = np.asarray(masks, dtype=bool)
    rw = np.zeros(mp.shape)
    nr = 0
    for i, m in enumerate(mk):
        lb, ct = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
        nr += ct
        for r in range(1, ct + 1):
            px = lb == r
            rw[i][px] = 1.0 / px.sum()
    nn_ = int((~mk).sum())
    if nr == 0 or nn_ == 0:
        return NAN
    od = np.argsort(-mp.ravel(), kind="stable")
    s = mp.ravel()[od]
    fpr = np.cumsum((~mk).ravel()[od]) / nn_
    pro = np.cumsum(rw.ravel()[od]) / nr
    lt = np.r_[s[1:] != s[:-1], True]
    fpr, pro = np.r_[0.0, fpr[lt]], np.r_[0.0, pro[lt]]
    ct = int(np.searchsorted(fpr, fpr_limit, side="right"))
    if ct < len(fpr):
        sl = (pro[ct] - pro[ct - 1]) / (fpr[ct] - fpr[ct - 1])
        at = pro[ct - 1] + sl * (fpr_limit - fpr[ct - 1])
        fpr, pro = np.r_[fpr[:ct], fpr_limit], np.r_[pro[:ct], at]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (pro[1:] + pro[:-1]) / 2)) / fpr_limit

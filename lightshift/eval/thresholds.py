"""Seuils de décision calculés sur des scores d'images normales."""
from __future__ import annotations

import math

import numpy as np


def conformal_rank(n: int, alpha: float) -> int:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha doit être dans ]0, 1[ ; reçu {alpha}")
    return math.ceil(round((n + 1) * (1 - alpha), 9))


def conformal_threshold(scores, alpha: float) -> float:
    """Seuil conforme : k-ième plus petit des n scores, k = ⌈(n+1)(1−α)⌉.

    Le seuil est infini (rien n'est rejeté) quand n < 1/α − 1, c'est-à-dire quand k > n.
    """
    s = np.sort(np.asarray(scores, dtype=float).ravel())
    if not np.isfinite(s).all():
        raise ValueError("Scores de calibration non finis")
    # L'arrondi évite qu'une erreur flottante (21 × 0,9 = 18,900000000000002) ne donne k + 1.
    k = conformal_rank(s.size, alpha)
    return math.inf if k > s.size else float(s[k - 1])

"""Seuils de décision calculés sur des scores d'images normales."""
from __future__ import annotations

import math

import numpy as np


def conformal_threshold(scores, alpha: float) -> float:
    """Seuil conforme : k-ième plus petit des n scores, k = ⌈(n+1)(1−α)⌉.

    Le seuil est infini (rien n'est rejeté) quand n < 1/α − 1, c'est-à-dire quand k > n.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha doit être dans ]0, 1[ ; reçu {alpha}")
    scores = np.sort(np.asarray(scores, dtype=float).ravel())
    if not np.isfinite(scores).all():
        raise ValueError("Scores de calibration non finis")
    # L'arrondi évite qu'une erreur flottante (21 × 0,9 = 18,900000000000002) ne donne k + 1.
    k = math.ceil(round((scores.size + 1) * (1 - alpha), 9))
    return math.inf if k > scores.size else float(scores[k - 1])

import math

import numpy as np
import pytest
from scipy import ndimage

from lightshift.eval.metrics import (
    au_pro, average_precision, best_f1, f1_at, fpr_at, image_auroc, pixel_auroc,
)

SCORES = np.array([0.1, 0.4, 0.35, 0.8])
LABELS = np.array([0, 0, 1, 1])


def test_image_auroc_hand_value():
    assert image_auroc(SCORES, LABELS) == pytest.approx(0.75)


def test_average_precision_hand_value():
    assert average_precision(SCORES, LABELS) == pytest.approx(5 / 6)


def test_f1_and_fpr_at_a_threshold():
    assert f1_at(SCORES, LABELS, 0.37) == pytest.approx(0.5)
    assert fpr_at(SCORES, LABELS, 0.37) == pytest.approx(0.5)


def test_threshold_is_strict():
    assert fpr_at(np.array([0.4, 0.2]), np.array([0, 0]), 0.4) == 0.0
    assert f1_at(np.array([0.4]), np.array([1]), 0.4) == 0.0


def test_best_f1_and_its_threshold():
    f1, th = best_f1(SCORES, LABELS)
    assert f1 == pytest.approx(0.8)
    assert f1_at(SCORES, LABELS, th) == pytest.approx(0.8)


def test_best_f1_with_tied_scores():
    s, y = np.array([0.5, 0.5, 0.5, 0.9]), np.array([0, 1, 1, 1])
    f1, th = best_f1(s, y)
    assert f1 == pytest.approx(6 / 7)
    assert f1_at(s, y, th) == pytest.approx(6 / 7)


def test_best_f1_never_splits_tied_scores():
    # Les deux images à 0,5 sont indissociables : aucun seuil ne rejette l'une sans l'autre.
    s, y = np.array([0.5, 0.5, 0.9]), np.array([1, 0, 1])
    f1, th = best_f1(s, y)
    assert f1 == pytest.approx(0.8)
    assert f1_at(s, y, th) == pytest.approx(0.8)


def test_undefined_metrics_return_nan():
    s, no = np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0])
    assert math.isnan(image_auroc(s, no))
    assert math.isnan(average_precision(s, no))
    assert math.isnan(f1_at(s, no, 0.5))
    assert all(math.isnan(v) for v in best_f1(s, no))
    assert math.isnan(fpr_at(s, np.array([1, 1, 1]), 0.5))
    em = np.zeros((1, 4, 4), dtype=bool)
    assert math.isnan(pixel_auroc(np.zeros((1, 4, 4)), em))
    assert math.isnan(au_pro(np.zeros((1, 4, 4)), em))


def _two_regions():
    mk = np.zeros((1, 10, 10), dtype=bool)
    mk[0, 0:2, 0:2] = True
    mk[0, 5:9, 5:9] = True
    return mk


def test_pixel_auroc():
    mk = _two_regions()
    assert pixel_auroc(mk.astype(float), mk) == pytest.approx(1.0)
    assert pixel_auroc(1.0 - mk.astype(float), mk) == pytest.approx(0.0)


def test_au_pro_of_a_perfect_map():
    mk = _two_regions()
    assert au_pro(mk.astype(float), mk) == pytest.approx(1.0)


def test_au_pro_of_a_constant_map_is_half_the_limit():
    mk = _two_regions()
    assert au_pro(np.zeros(mk.shape), mk, fpr_limit=0.3) == pytest.approx(0.15)


def test_au_pro_weights_regions_equally():
    # Seule la petite région (4 pixels sur 20) est détectée : PRO = 1/2, pas 4/20.
    mk = _two_regions()
    mp = np.zeros(mk.shape)
    mp[0, 0:2, 0:2] = 1.0
    assert au_pro(mp, mk, fpr_limit=0.3) == pytest.approx(0.575)
    assert au_pro(mp, mk, fpr_limit=0.05) == pytest.approx(0.5125)


def test_au_pro_uses_eight_connectivity():
    # (1,1), (1,2) et (2,3) forment une seule région ; deux pixels sur trois sont détectés.
    mk = np.zeros((1, 6, 6), dtype=bool)
    mk[0, 1, 1] = mk[0, 1, 2] = mk[0, 2, 3] = True
    mp = np.zeros(mk.shape)
    mp[0, 1, 1] = mp[0, 1, 2] = 1.0
    assert au_pro(mp, mk, fpr_limit=0.3) == pytest.approx(2 / 3 + (1 / 3) * 0.15)


def _au_pro_by_threshold_sweep(maps, masks, fpr_limit):
    """Implémentation indépendante : un point de courbe par seuil distinct, intégration par trapèzes."""
    rg = []
    for i, m in enumerate(masks):
        lb, ct = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
        rg += [(i, lb == r) for r in range(1, ct + 1)]
    nm = ~masks
    pts = [(0.0, 0.0)]
    for th in sorted(np.unique(maps), reverse=True):
        dt = maps >= th
        fpr = (dt & nm).sum() / nm.sum()
        pts.append((fpr, np.mean([dt[i][r].mean() for i, r in rg])))
    ar = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 >= fpr_limit:
            break
        if x1 > fpr_limit:
            y1 = y0 + (y1 - y0) * (fpr_limit - x0) / (x1 - x0)
            x1 = fpr_limit
        ar += (x1 - x0) * (y0 + y1) / 2
    return ar / fpr_limit


@pytest.mark.parametrize("fpr_limit", [0.05, 0.3, 1.0])
def test_au_pro_matches_a_brute_force_threshold_sweep(fpr_limit):
    rn = np.random.default_rng(0)
    for _ in range(20):
        mk = rn.random((3, 12, 12)) > 0.8
        mp = np.round(rn.random((3, 12, 12)) + 0.5 * mk, 1)  # nombreux ex æquo
        assert au_pro(mp, mk, fpr_limit) == pytest.approx(_au_pro_by_threshold_sweep(mp, mk, fpr_limit))


def test_au_pro_pools_regions_across_images():
    mk = np.zeros((2, 4, 4), dtype=bool)
    mk[0, 0, 0] = True
    mk[1, 3, 3] = True
    mp = np.zeros(mk.shape)
    mp[0, 0, 0] = 1.0
    assert au_pro(mp, mk, fpr_limit=0.3) == pytest.approx(0.575)

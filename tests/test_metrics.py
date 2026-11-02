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
    f1, threshold = best_f1(SCORES, LABELS)
    assert f1 == pytest.approx(0.8)
    assert f1_at(SCORES, LABELS, threshold) == pytest.approx(0.8)


def test_best_f1_with_tied_scores():
    scores, labels = np.array([0.5, 0.5, 0.5, 0.9]), np.array([0, 1, 1, 1])
    f1, threshold = best_f1(scores, labels)
    assert f1 == pytest.approx(6 / 7)
    assert f1_at(scores, labels, threshold) == pytest.approx(6 / 7)


def test_best_f1_never_splits_tied_scores():
    # Les deux images à 0,5 sont indissociables : aucun seuil ne rejette l'une sans l'autre.
    scores, labels = np.array([0.5, 0.5, 0.9]), np.array([1, 0, 1])
    f1, threshold = best_f1(scores, labels)
    assert f1 == pytest.approx(0.8)
    assert f1_at(scores, labels, threshold) == pytest.approx(0.8)


def test_undefined_metrics_return_nan():
    scores, normal_only = np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0])
    assert math.isnan(image_auroc(scores, normal_only))
    assert math.isnan(average_precision(scores, normal_only))
    assert math.isnan(f1_at(scores, normal_only, 0.5))
    assert all(math.isnan(v) for v in best_f1(scores, normal_only))
    assert math.isnan(fpr_at(scores, np.array([1, 1, 1]), 0.5))
    empty = np.zeros((1, 4, 4), dtype=bool)
    assert math.isnan(pixel_auroc(np.zeros((1, 4, 4)), empty))
    assert math.isnan(au_pro(np.zeros((1, 4, 4)), empty))


def _two_regions():
    mask = np.zeros((1, 10, 10), dtype=bool)
    mask[0, 0:2, 0:2] = True
    mask[0, 5:9, 5:9] = True
    return mask


def test_pixel_auroc():
    mask = _two_regions()
    assert pixel_auroc(mask.astype(float), mask) == pytest.approx(1.0)
    assert pixel_auroc(1.0 - mask.astype(float), mask) == pytest.approx(0.0)


def test_au_pro_of_a_perfect_map():
    mask = _two_regions()
    assert au_pro(mask.astype(float), mask) == pytest.approx(1.0)


def test_au_pro_of_a_constant_map_is_half_the_limit():
    mask = _two_regions()
    assert au_pro(np.zeros(mask.shape), mask, fpr_limit=0.3) == pytest.approx(0.15)


def test_au_pro_weights_regions_equally():
    # Seule la petite région (4 pixels sur 20) est détectée : PRO = 1/2, pas 4/20.
    mask = _two_regions()
    maps = np.zeros(mask.shape)
    maps[0, 0:2, 0:2] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(0.575)
    assert au_pro(maps, mask, fpr_limit=0.05) == pytest.approx(0.5125)


def test_au_pro_uses_eight_connectivity():
    # (1,1), (1,2) et (2,3) forment une seule région ; deux pixels sur trois sont détectés.
    mask = np.zeros((1, 6, 6), dtype=bool)
    mask[0, 1, 1] = mask[0, 1, 2] = mask[0, 2, 3] = True
    maps = np.zeros(mask.shape)
    maps[0, 1, 1] = maps[0, 1, 2] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(2 / 3 + (1 / 3) * 0.15)


def _au_pro_by_threshold_sweep(maps, masks, fpr_limit):
    """Implémentation indépendante : un point de courbe par seuil distinct, intégration par trapèzes."""
    regions = []
    for i, mask in enumerate(masks):
        labeled, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        regions += [(i, labeled == r) for r in range(1, count + 1)]
    normal = ~masks
    points = [(0.0, 0.0)]
    for threshold in sorted(np.unique(maps), reverse=True):
        detected = maps >= threshold
        fpr = (detected & normal).sum() / normal.sum()
        points.append((fpr, np.mean([detected[i][region].mean() for i, region in regions])))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 >= fpr_limit:
            break
        if x1 > fpr_limit:
            y1 = y0 + (y1 - y0) * (fpr_limit - x0) / (x1 - x0)
            x1 = fpr_limit
        area += (x1 - x0) * (y0 + y1) / 2
    return area / fpr_limit


@pytest.mark.parametrize("fpr_limit", [0.05, 0.3, 1.0])
def test_au_pro_matches_a_brute_force_threshold_sweep(fpr_limit):
    rng = np.random.default_rng(0)
    for _ in range(20):
        masks = rng.random((3, 12, 12)) > 0.8
        maps = np.round(rng.random((3, 12, 12)) + 0.5 * masks, 1)  # nombreux ex æquo
        expected = _au_pro_by_threshold_sweep(maps, masks, fpr_limit)
        assert au_pro(maps, masks, fpr_limit) == pytest.approx(expected)


def test_au_pro_pools_regions_across_images():
    mask = np.zeros((2, 4, 4), dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 3, 3] = True
    maps = np.zeros(mask.shape)
    maps[0, 0, 0] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(0.575)

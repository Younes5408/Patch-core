import dataclasses

import numpy as np
import pytest
import torch
from conftest import FakeExtractor

from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import Condition
from lightshift.eval.metrics import image_auroc, pixel_auroc
from lightshift.pipeline import build_bank, channel_stats, score_images


def _train_test(root):
    sm = index_category(root, "toy")
    return [s for s in sm if s.split == "train"], [s for s in sm if s.split == "test"]


def test_bank_size_follows_the_coreset_fraction(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0, batch_size=5)
    assert len(bk) == int(12 * 28 * 28 * 0.1)


def test_scores_and_maps(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    sc, mp = score_images(te, bk, fake_extractor)
    assert sc.shape == (8,) and mp.shape == (8, 224, 224)
    assert np.isfinite(sc).all() and np.isfinite(mp).all()
    y = np.array([s.label for s in te])
    assert sc[y == 1].min() > sc[y == 0].max()
    mk = np.stack([load_mask(s.mask_path).numpy() for s in te])
    assert pixel_auroc(mp, mk) > 0.9


def test_empty_sample_list_gives_empty_arrays(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    sc, mp = score_images([], bk, fake_extractor)
    assert sc.shape == (0,) and mp.shape == (0, 224, 224)


def test_batch_size_does_not_change_scores(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    cd = Condition("shading", 0.5)
    a, _ = score_images(te, bk, fake_extractor, cd, seed=0, batch_size=1)
    b, _ = score_images(te[::-1], bk, fake_extractor, cd, seed=0, batch_size=8)
    assert np.allclose(a, b[::-1], atol=1e-4)


def test_coreset_seed_changes_the_bank(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    a = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    b = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    c = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=1)
    assert torch.equal(a.bank, b.bank)
    assert not torch.equal(a.bank, c.bank)


def test_shading_direction_is_drawn_per_image_and_per_seed(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    og = next(s for s in te if s.label == 0)
    tw = dataclasses.replace(og, image_id="toy/test/good/twin")  # même fichier, autre identifiant
    cd = Condition("shading", 0.7)
    rf, _ = score_images([og, tw], bk, fake_extractor)
    assert rf[0] == rf[1]
    sh, _ = score_images([og, tw], bk, fake_extractor, cd, seed=0)
    assert sh[0] != sh[1]
    rs, _ = score_images([og], bk, fake_extractor, cd, seed=1)
    assert rs[0] != sh[0]


def test_lighting_shift_raises_scores_of_normal_images(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    nm = [s for s in te if s.label == 0]
    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0)
    rf, _ = score_images(nm, bk, fake_extractor)
    sh, _ = score_images(nm, bk, fake_extractor, Condition("brightness", 2.0))
    assert sh.min() > rf.max()


def test_feature_transform_is_applied_to_bank_and_queries(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    cl = []

    def tf(features):
        cl.append(len(features["layer2"]))
        return {k: m * 0 for k, m in features.items()}

    bk = build_bank(tr, fake_extractor, 0.1, seed=0, batch_size=6, feature_transform=tf)
    sc, _ = score_images(te, bk, fake_extractor, batch_size=8, feature_transform=tf)
    assert cl == [6, 6, 8]
    assert np.allclose(sc, 0)


def test_bank_augment_adds_images_to_the_bank(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    seen = []

    def ag(image, image_id):
        seen.append(image_id)
        return [image, image.flip(-1)]

    bk = build_bank(tr, fake_extractor, coreset_fraction=1.0, seed=0, bank_augment=ag)
    assert len(bk) == 2 * 12 * 28 * 28
    assert seen == [s.image_id for s in tr]


def test_empty_bank_is_rejected(fake_extractor):
    with pytest.raises(ValueError, match="Aucune image"):
        build_bank([], fake_extractor, coreset_fraction=0.1, seed=0)


def test_preprocess_sees_the_shifted_image_everywhere(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    mx = []

    def pp(im):
        mx.append(float(im.max()))
        return im * 0.5

    bk = build_bank(tr, fake_extractor, coreset_fraction=0.1, seed=0, preprocess=pp)
    assert len(mx) == len(tr)
    n = len(mx)
    score_images(te[:2], bk, fake_extractor, Condition("brightness", 2.0), preprocess=pp)
    channel_stats(tr[:2], fake_extractor, Condition("brightness", 2.0), preprocess=pp)
    assert len(mx) == n + 4
    # B0 reçoit l'image déjà décalée : la luminosité doublée sature au moins un pixel.
    assert all(v == 1.0 for v in mx[n:])


def test_preprocess_none_changes_nothing(toy_root, fake_extractor):
    tr, te = _train_test(toy_root)
    a = score_images(te, build_bank(tr, fake_extractor, 0.1, seed=0), fake_extractor)[0]
    b = score_images(te, build_bank(tr, fake_extractor, 0.1, seed=0, preprocess=None), fake_extractor,
                     preprocess=None)[0]
    assert np.array_equal(a, b)


class Big(FakeExtractor):
    """Backbone factice à entrée 448 px, comme DINOv2 : une seule carte « last »."""

    resize, crop = 512, 448

    def __call__(self, images):
        assert images.shape[-2:] == (448, 448)
        return {"last": torch.nn.functional.avg_pool2d(images, 14)}


def test_input_size_follows_the_backbone_and_maps_stay_224(toy_root):
    tr, te = _train_test(toy_root)
    ex = Big()
    bk = build_bank(tr, ex, coreset_fraction=0.1, seed=0)
    assert len(bk) == int(12 * 32 * 32 * 0.1)
    sc, mp = score_images(te, bk, ex)
    assert mp.shape == (8, 224, 224)
    st = channel_stats(tr[:2], ex)
    assert set(st["representation"]) == {"last", "patch"}


@pytest.mark.slow
def test_end_to_end_with_the_real_backbone(toy_root):
    from lightshift.features.extractor import Extractor

    tr, te = _train_test(toy_root)
    ex = Extractor()
    bk = build_bank(tr, ex, coreset_fraction=0.1, seed=0, batch_size=4)
    sc, mp = score_images(te, bk, ex, batch_size=4)
    y = np.array([s.label for s in te])
    mk = np.stack([load_mask(s.mask_path).numpy() for s in te])
    assert image_auroc(sc, y) == 1.0
    assert pixel_auroc(mp, mk) > 0.95


def test_channel_stats_has_three_representations(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    fr = channel_stats(tr[:4], fake_extractor)
    assert set(fr["representation"]) == {"layer2", "layer3", "patch"}
    ct = fr.groupby("representation").size()
    assert ct["layer2"] == 3 and ct["layer3"] == 3 and ct["patch"] == 1024


def test_channel_stats_do_not_depend_on_order_or_batch(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    cd = Condition("shading", 0.5)
    a = channel_stats(tr[:6], fake_extractor, cd, seed=3, batch_size=2)
    b = channel_stats(tr[:6][::-1], fake_extractor, cd, seed=3, batch_size=4)
    np.testing.assert_allclose(a[["mean", "std"]], b[["mean", "std"]], atol=1e-5)


def test_channel_stats_move_under_a_shift(toy_root, fake_extractor):
    tr, _ = _train_test(toy_root)
    rf = channel_stats(tr[:4], fake_extractor)
    lt = channel_stats(tr[:4], fake_extractor, Condition("brightness", 2.0))
    l2 = rf["representation"] == "layer2"
    assert (lt.loc[l2, "mean"].to_numpy() > rf.loc[l2, "mean"].to_numpy() + 1e-3).all()


def test_channel_stats_refuse_an_empty_list(fake_extractor):
    with pytest.raises(ValueError):
        channel_stats([], fake_extractor)

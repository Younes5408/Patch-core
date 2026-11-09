import dataclasses

import numpy as np
import pytest
import torch

from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import Condition
from lightshift.eval.metrics import image_auroc, pixel_auroc
from lightshift.pipeline import build_bank, channel_stats, score_images


def _train_test(root):
    samples = index_category(root, "toy")
    return [s for s in samples if s.split == "train"], [s for s in samples if s.split == "test"]


def test_bank_size_follows_the_coreset_fraction(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0, batch_size=5)
    assert len(bank) == int(12 * 28 * 28 * 0.1)


def test_scores_and_maps(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    scores, maps = score_images(test, bank, fake_extractor)
    assert scores.shape == (8,) and maps.shape == (8, 224, 224)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()
    labels = np.array([s.label for s in test])
    assert scores[labels == 1].min() > scores[labels == 0].max()
    masks = np.stack([load_mask(s.mask_path).numpy() for s in test])
    assert pixel_auroc(maps, masks) > 0.9


def test_empty_sample_list_gives_empty_arrays(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    scores, maps = score_images([], bank, fake_extractor)
    assert scores.shape == (0,) and maps.shape == (0, 224, 224)


def test_batch_size_does_not_change_scores(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    condition = Condition("shading", 0.5)
    one, _ = score_images(test, bank, fake_extractor, condition, seed=0, batch_size=1)
    many, _ = score_images(test[::-1], bank, fake_extractor, condition, seed=0, batch_size=8)
    assert np.allclose(one, many[::-1], atol=1e-4)


def test_coreset_seed_changes_the_bank(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    first = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    again = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    other = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=1)
    assert torch.equal(first.bank, again.bank)
    assert not torch.equal(first.bank, other.bank)


def test_shading_direction_is_drawn_per_image_and_per_seed(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    original = next(s for s in test if s.label == 0)
    twin = dataclasses.replace(original, image_id="toy/test/good/twin")  # même fichier, autre identifiant
    condition = Condition("shading", 0.7)
    reference, _ = score_images([original, twin], bank, fake_extractor)
    assert reference[0] == reference[1]
    shaded, _ = score_images([original, twin], bank, fake_extractor, condition, seed=0)
    assert shaded[0] != shaded[1]
    reseeded, _ = score_images([original], bank, fake_extractor, condition, seed=1)
    assert reseeded[0] != shaded[0]


def test_lighting_shift_raises_scores_of_normal_images(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    normal = [s for s in test if s.label == 0]
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    reference, _ = score_images(normal, bank, fake_extractor)
    shifted, _ = score_images(normal, bank, fake_extractor, Condition("brightness", 2.0))
    assert shifted.min() > reference.max()


def test_feature_transform_is_applied_to_bank_and_queries(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    calls = []

    def transform(features):
        calls.append(len(features["layer2"]))
        return {name: fmap * 0 for name, fmap in features.items()}

    bank = build_bank(train, fake_extractor, 0.1, seed=0, batch_size=6, feature_transform=transform)
    scores, _ = score_images(test, bank, fake_extractor, batch_size=8, feature_transform=transform)
    assert calls == [6, 6, 8]
    assert np.allclose(scores, 0)


def test_bank_augment_adds_images_to_the_bank(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    seen = []

    def augment(image, image_id):
        seen.append(image_id)
        return [image, image.flip(-1)]

    bank = build_bank(train, fake_extractor, coreset_fraction=1.0, seed=0, bank_augment=augment)
    assert len(bank) == 2 * 12 * 28 * 28
    assert seen == [s.image_id for s in train]


def test_empty_bank_is_rejected(fake_extractor):
    with pytest.raises(ValueError, match="Aucune image"):
        build_bank([], fake_extractor, coreset_fraction=0.1, seed=0)


@pytest.mark.slow
def test_end_to_end_with_the_real_backbone(toy_root):
    from lightshift.features.extractor import Extractor

    train, test = _train_test(toy_root)
    extractor = Extractor()
    bank = build_bank(train, extractor, coreset_fraction=0.1, seed=0, batch_size=4)
    scores, maps = score_images(test, bank, extractor, batch_size=4)
    labels = np.array([s.label for s in test])
    masks = np.stack([load_mask(s.mask_path).numpy() for s in test])
    assert image_auroc(scores, labels) == 1.0
    assert pixel_auroc(maps, masks) > 0.95


def test_channel_stats_has_three_representations(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    frame = channel_stats(train[:4], fake_extractor)
    assert set(frame["representation"]) == {"layer2", "layer3", "patch"}
    counts = frame.groupby("representation").size()
    assert counts["layer2"] == 3 and counts["layer3"] == 3 and counts["patch"] == 1024


def test_channel_stats_do_not_depend_on_order_or_batch(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    shift = Condition("shading", 0.5)
    first = channel_stats(train[:6], fake_extractor, shift, seed=3, batch_size=2)
    other = channel_stats(train[:6][::-1], fake_extractor, shift, seed=3, batch_size=4)
    np.testing.assert_allclose(first[["mean", "std"]], other[["mean", "std"]], atol=1e-5)


def test_channel_stats_move_under_a_shift(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    ref = channel_stats(train[:4], fake_extractor)
    lit = channel_stats(train[:4], fake_extractor, Condition("brightness", 2.0))
    l2 = ref["representation"] == "layer2"
    assert (lit.loc[l2, "mean"].to_numpy() > ref.loc[l2, "mean"].to_numpy() + 1e-3).all()


def test_channel_stats_refuse_an_empty_list(fake_extractor):
    with pytest.raises(ValueError):
        channel_stats([], fake_extractor)

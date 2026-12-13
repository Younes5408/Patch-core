"""Vérifications sans poids, GPU ni images MVTec."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_toy_category
from lightshift.eval.complements_ablations import (
    _conditions, ablations, compare, dino, select_banks,
)
from lightshift.eval.complements_qr6 import (
    CONDITIONS, compare_qr6, perturb, qr6, recovery,
)
from lightshift.eval.complements_summary import regenerate
from lightshift.patchcore.coreset import greedy_coreset


class ToyExtractor:
    device = torch.device("cpu")
    resize = crop = 24

    def __call__(self, images):
        pool = torch.nn.functional.adaptive_avg_pool2d
        return {"layer2": pool(images, (3, 3)), "layer3": pool(images, (2, 2))}


@pytest.fixture
def toy(tmp_path):
    make_toy_category(tmp_path, n_train=90, n_good=3, n_defect=3, size=64)
    return tmp_path


def test_qr6_transforms_are_bounded_and_deterministic():
    image = torch.rand(3, 24, 24)
    for c in CONDITIONS[1:]:
        shifted = perturb(image, c, 42)
        assert shifted.shape == image.shape
        assert 0 <= shifted.min() <= shifted.max() <= 1
        torch.testing.assert_close(shifted, perturb(image, c, 42))
        assert not torch.equal(image, shifted)
    ones = torch.ones_like(image)
    torch.testing.assert_close(perturb(ones, CONDITIONS[-1], 0), ones)
    assert np.isnan(recovery(99, 98, 99))
    assert recovery(99, 95, 96) == pytest.approx(.25)
    assert recovery(99, 95, 93) == pytest.approx(-.5)


def test_qr6_scores_and_checksums(toy):
    args = (toy, toy / "qr6", ToyExtractor(), "toy")
    first = qr6(*args)
    pd.testing.assert_frame_equal(first, qr6(*args))
    assert len(first) == len(CONDITIONS)
    assert first.filter(regex="^(fpr|tpr|f1)").ge(0).all().all()
    assert first.filter(regex="^(fpr|tpr|f1)").le(1).all().all()
    path = toy / "qr6" / "toy" / "scores.parquet"
    frame = pd.read_parquet(path)
    table, summary = regenerate(toy / "qr6", write=False)
    pd.testing.assert_frame_equal(first, table)
    assert set(summary.family) == {"blur", "perspective"}
    with pytest.raises(ValueError):
        compare_qr6(frame.iloc[:-1])
    path.write_bytes(b"corrompu")
    with pytest.raises(ValueError, match="incompatible"):
        qr6(*args)


def test_equal_budget_prefix_coresets():
    x = torch.randn(17, 13, 5)
    y = torch.randn_like(x)
    base = select_banks(x, 0, [1, 10, 25])
    augmented = select_banks(x, 0, [1, 10, 25], y)
    for pct in (1, 10, 25):
        assert len(base[pct]) == len(augmented[pct]) == int(17*13*pct/100)
        vectors = x.flatten(0, 1)
        selected = greedy_coreset(vectors, pct / 100, 0)
        torch.testing.assert_close(base[pct].bank, vectors[selected])
        vectors = torch.stack([x, y], dim=1).reshape(-1, 5)
        selected = greedy_coreset(vectors, pct / 200, 0)
        torch.testing.assert_close(augmented[pct].bank, vectors[selected])
    with pytest.raises(ValueError):
        select_banks(x, 0, [10], y[:-1])


def test_ablation_table(toy):
    assert [c.name for c in _conditions(True)] == [
        "reference", "gamma_2", "brightness_1.5", "contrast_0.5", "color_temp_0.2", "shading_0.5"]
    out = toy / "wrn"
    result = ablations(toy, out, ToyExtractor(), "toy", quick=True)
    assert len(result) == 6 * 12
    assert result[result.method == "b1_25pct"].baseline.eq("vanilla_25pct").all()
    assert result[result.method == "vanilla"].delta_auroc.eq(0).all()
    table, summary = regenerate(out)
    pd.testing.assert_frame_equal(result, table)
    assert len(summary) == 12
    scores = pd.read_parquet(out / "toy" / "scores.parquet")
    scores.loc[scores.method == "b1", "bank_size"] += 1
    with pytest.raises(ValueError, match="inégal"):
        compare(scores)


@pytest.mark.parametrize("b0", [True, False])
def test_dino_no_overlap(toy, b0):
    out = toy / "dino"
    result = dino(toy, out, ToyExtractor(), "toy", b0=b0)
    assert len(result) == (11 * 2 if b0 else 16 * 4)
    assert result.n_calib.eq(30 if b0 else 10).all()
    config = json.loads((out / "toy" / "config.json").read_text(encoding="utf-8"))
    scores = pd.read_parquet(out / "toy" / "scores.parquet")
    assert len(config["adaptation_ids"]) == (0 if b0 else 20)
    assert set(config["adaptation_ids"]).isdisjoint(scores.image_id)
    assert set(config["split"]["bank"]).isdisjoint(scores.image_id)
    assert set(scores.method) == ({"vanilla", "b0"} if b0 else {"vanilla", "b1", "b2a", "b2c"})
    table, summary = regenerate(out)
    pd.testing.assert_frame_equal(result, table)
    assert len(summary) == (2 if b0 else 4)
    assert (out / "hb0.csv").exists() == b0
    if b0:
        regenerate(out, write=False)
        verdict = pd.read_csv(out / "hb0.csv")
        verdict["n_global"] += 1
        verdict.to_csv(out / "hb0.csv", index=False)
        with pytest.raises(AssertionError):
            regenerate(out, write=False)

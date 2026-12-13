"""Contrôles indépendants du GPU pour EfficientAD et les latences appariées."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from lightshift.data.shifts import REFERENCE, conditions_for
from lightshift.eval import efficientad, efficientad_compare
from lightshift.eval.cost import summarize


def test_map_export_uses_same_example_per_type_and_checks_score(tmp_path):
    samples = {i: SimpleNamespace(defect_type=kind) for i, kind in
               zip(["a", "b", "c"], ["good", "good", "crack"])}
    maps = torch.arange(12.).reshape(3, 1, 2, 2)
    prediction = SimpleNamespace(anomaly_map=maps, pred_score=maps.amax((-2, -1)))
    efficientad.diagnostic_maps(prediction, list(samples), samples, REFERENCE, tmp_path)
    with np.load(tmp_path / "reference" / "good.npz") as saved:
        assert saved["image_id"].item() == "a"
        np.testing.assert_array_equal(saved["anomaly_map"], maps[0, 0])
    assert len(list((tmp_path / "reference").glob("*.npz"))) == 2
    prediction.pred_score[0] += 1
    with pytest.raises(AssertionError):
        efficientad.diagnostic_maps(prediction, list(samples), samples, REFERENCE, tmp_path)


def test_batches_are_normal_and_keep_last_partial_batch():
    batches = list(efficientad.batches(torch.arange(5), size=2))
    assert [len(b.image) for b in batches] == [2, 2, 1]
    assert all(not b.gt_label.any() for b in batches)


@pytest.fixture
def mock_sp6(tmp_path):
    reference = []
    for category in efficientad_compare.DINO_CATEGORIES:
        folder = tmp_path / "efficientad_sp6" / category
        folder.mkdir(parents=True)
        normal = [f"{category}/train/good/{i}" for i in range(50)]
        config = dict(category=category, seed=0, steps=70000, model="small", anomalib="2.1.0",
                      train_ids=[category + "/train/good/51"], map_norm_ids=normal[:25],
                      threshold_ids=normal[25:])
        (folder / "config.json").write_text(json.dumps(config))
        efficient = []
        for condition in conditions_for("test"):
            for i, image in enumerate(normal + [category+"/test/good/0", category+"/test/bad/0"]):
                row = dict(category=category, seed=0, condition=condition.name, image_id=image,
                           label=int(i == 51), score=float(i == 51), role="calib" if i < 50 else "test")
                reference.extend(dict(row, method=m) for m in ("vanilla", "b2b"))
                if i >= 25:
                    efficient.append(dict(row, method="efficientad"))
        pd.DataFrame(efficient).to_parquet(folder / "scores.parquet", index=False)
    root = tmp_path / "sp3_wrn_kaggle_v1"
    root.mkdir()
    pd.DataFrame(reference).to_parquet(root / "scores.parquet", index=False)
    return tmp_path


def test_efficientad_complete_comparison(mock_sp6):
    data = efficientad_compare.compare(mock_sp6)
    assert len(data) == 288 and data.n_calib.eq(25).all()
    assert data.auroc.eq(100).all() and data.delta_vs_vanilla.eq(0).all()
    assert data.tpr.eq(1).all() and data.fpr.eq(0).all()


@pytest.mark.parametrize("error", ["duplicate", "nan", "overlap", "wrong_steps"])
def test_efficientad_rejects_corruption(mock_sp6, error):
    folder = mock_sp6 / "efficientad_sp6" / "bottle"
    if error in ("duplicate", "nan"):
        scores = pd.read_parquet(folder / "scores.parquet")
        if error == "duplicate":
            scores.iloc[1] = scores.iloc[0]
        else:
            scores.loc[0, "score"] = np.nan
        scores.to_parquet(folder / "scores.parquet", index=False)
    else:
        cfg = json.loads((folder / "config.json").read_text())
        if error == "overlap":
            cfg["threshold_ids"][0] = cfg["map_norm_ids"][0]
        else:
            cfg["steps"] = 1
        (folder / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        efficientad_compare.compare(mock_sp6)


def test_cost_is_paired_by_image_and_requires_full_grid():
    data = pd.DataFrame([
        dict(method=method, b3=False, image_id=name, latency_ms=ms, build_s=1.,
             calib_s=.1, vectors=10, bank_bytes=40960)
        for method, factor in [("vanilla", 1.), ("b2b", 1.1)]
        for name, ms in [("image_1", 10*factor), ("image_2", 50*factor)]
    ])
    table = summarize(data.sample(frac=1, random_state=0)).set_index("method")
    assert table.at["b2b", "surcout_pct"] == pytest.approx(10.)
    assert table.at["vanilla", "surcout_pct"] == 0
    with pytest.raises(ValueError, match="incomplètes"):
        summarize(data.iloc[:-1])

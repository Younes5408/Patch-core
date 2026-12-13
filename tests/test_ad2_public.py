"""SP6 MVTec AD 2 sur CPU avec un mini-lot synthétique, sans téléchargement."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch.nn.functional as F

from lightshift.data.mvtec import Sample
from lightshift.eval import ad2_data as data
from lightshift.eval import ad2_private as private
from lightshift.eval import ad2_public as public


def test_ad2_manifest_counts():
    images = [item for category in data.CATEGORIES for item in data.public_ids(category).values()]
    assert len(images) == 1084
    assert sum(light == "regular" for light, _ in images) == 184
    assert sum(label for light, label in images if light != "regular") == 585
    assert sum(len(set(light for light, _ in data.public_ids(category).values()))
               for category in data.CATEGORIES) == 47


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    monkeypatch.setitem(data.COHORTS, "toy", (4, 2, 2, 0, 2))
    ids = {f"test_public/{kind}/000_{light}": (light, label)
           for kind, label in (("good", 0), ("bad", 1)) for light in ("regular", "overexposed")}
    monkeypatch.setattr(data, "public_ids", lambda category: ids)
    monkeypatch.setattr(public, "public_ids", data.public_ids)
    monkeypatch.setattr(data, "CATEGORIES", ("toy",))
    monkeypatch.setattr(public, "CATEGORIES", ("toy",))
    folder = tmp_path / "data" / "toy"
    rng = np.random.default_rng(0)
    for name in sorted(data.expected_paths("toy") | data.expected_paths("toy", private=True)):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if "ground_truth" in name:
            arr = np.zeros((16, 32), dtype=np.uint8)
        else:
            arr = rng.integers(20, 150, (16, 32, 3), dtype=np.uint8)
        if "/bad/" in name:
            arr[:4, :6] = 250
        Image.fromarray(arr).save(path)
    return folder


def test_ad2_stage_verifies_sha_and_keeps_only_public(cohort, tmp_path, monkeypatch):
    archive = tmp_path / "sample.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(cohort, arcname="mvtec_ad_2/toy")
        tar.addfile(tarfile.TarInfo("mvtec_ad_2/toy/../../../stray.png"), io.BytesIO())
    target = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        data.extract(archive, target)
    assert not target.exists()
    monkeypatch.setattr(data, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    data.extract(archive, target)
    assert set(data.check_files(target / "toy")) == data.expected_paths("toy")
    assert not (target / "toy" / "test_private").exists()
    assert not (tmp_path / "stray.png").exists()
    with pytest.raises(FileExistsError):
        data.extract(archive, target)


def test_ad2_full_frame_mask_and_separate_private_splits(cohort, tmp_path):
    splits = public.prepare(cohort, tmp_path / "cache")
    assert set(splits) == {"train", "validation", "test_public"}
    bad = next(sample for sample in splits["test_public"] if sample.label)
    with Image.open(bad.path) as image:
        assert image.size == (224, 224)
        assert image.getpixel((0, 0)) == (250, 250, 250)
    assert public.mask_at_input_size(bad)[0, 0]
    assert not public.mask_at_input_size(splits["validation"][0]).any()
    other = public.prepare(cohort, tmp_path / "private", private=True)
    assert "test_public" not in other
    assert all(s.mask_path is None and s.label == -1 for s in other["test_private_mixed"])


def test_ad2_rejects_missing_mask_or_substituted_image(cohort):
    mask = next((cohort / "test_public" / "ground_truth").rglob("*.png"))
    mask.rename(mask.with_name("unrelated.png"))
    with pytest.raises(ValueError, match="fichiers manquants"):
        data.check_files(cohort)


def test_ad2_population_threshold_and_healthy_validation_only():
    assert public._threshold(np.array([1., 3.])) == 5.
    with pytest.raises(ValueError, match="non finis"):
        public._threshold(np.array([np.inf]))
    good = Sample("train/good/000_regular", Path("a"), "train", 0, "good", None)
    leak = Sample("test_public/good/000_regular", Path("b"), "test_public", 0, "good", None)
    with pytest.raises(ValueError, match="validation"):
        public.fit("vanilla", None, None, [good], [leak])


class TinyExtractor:
    def __init__(self, device):
        self.device = device

    def __call__(self, images):
        return {"layer2": F.adaptive_avg_pool2d(images, 4), "layer3": F.adaptive_avg_pool2d(images, 2)}


def test_ad2_run_summary_and_corruption_checks(cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(public, "Extractor", TinyExtractor)
    results = tmp_path / "results"
    public.run_category(cohort.parent, results, "toy", "cpu")
    result = results / "mvtec_ad2_toy_public_pilot"
    config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    assert {row["bank_vectors"] for row in config["thresholds"].values()} == {6}
    assert not config["archive_checksum_verified"]
    assert len(public.category_table(result, "toy")) == 6
    summary = public.analyze(results, results / "aggregate")
    assert set(summary[summary.subset == "all"].images) == {4}
    pd.testing.assert_frame_equal(summary, public.analyze(results, results / "aggregate"))
    with pytest.raises(FileExistsError):
        public.run_category(cohort.parent, results, "toy", "cpu")
    csv = result / "comparison.csv"
    table = pd.read_csv(csv)
    wrong = table.copy()
    wrong.loc[0, "image_fpr"] = 1 - wrong.loc[0, "image_fpr"]
    wrong.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="incompatibles"):
        public.category_table(result, "toy")
    table.to_csv(csv, index=False)
    scores = pd.read_parquet(result / "scores.parquet")
    scores.loc[0, "image_id"] = "000_unknown"
    scores.to_parquet(result / "scores.parquet", index=False)
    with pytest.raises(ValueError, match="Identifiants"):
        public.category_table(result, "toy")


def test_ad2_equal_category_weight_and_pooled_counts():
    rows = []
    for category, light, rate, good in [("a", "shift_1", 0., 4), ("a", "shift_2", 0., 4),
                                        ("b", "shift_1", 1., 2)]:
        rows.append(dict(category=category, lighting=light, method="vanilla", images=good + 1,
                         tp=1, fp=int(rate * good), tn=int((1 - rate) * good), fn=0,
                         **{key: rate for key in public.METRICS}))
    row = public.summarize(pd.DataFrame(rows)).iloc[0]
    assert row.macro_image_fpr == .5
    assert row.pooled_image_fpr == .2
    assert row.pooled_image_precision == .6


def test_ad2_private_format_and_strict_threshold(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    sample = Sample("test_private/000_regular", Path("000_regular.png"), "test_private", -1, "unknown", None)
    scores = np.ones((224, 224), np.float32)
    scores[0, 1] = 2
    private.write_maps(tmp_path, "can", sample, scores, 1.)
    continuous = tifffile.imread(tmp_path / "anomaly_images/can/test_private/000_regular.tiff")
    assert continuous.dtype == np.float16 and continuous.shape == (224, 224)
    with Image.open(tmp_path / "anomaly_images_thresholded/can/test_private/000_regular.png") as mask:
        assert list(np.asarray(mask)[0, :2]) == [0, 255]

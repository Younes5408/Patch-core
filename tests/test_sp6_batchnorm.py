"""SP6 sur CPU, sans téléchargement de modèle ni jeu d'images."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from lightshift.data.shifts import REFERENCE, conditions_for
from lightshift.eval import sp6_batchnorm as bn
from lightshift.eval import sp6_batchnorm_analysis as analysis
from lightshift.eval.sp6_batchnorm_analysis import comparison, summarize


class ToyExtractor:
    device = torch.device("cpu")

    def __init__(self):
        self.model = nn.BatchNorm2d(1).eval()

    def __call__(self, batch):
        return self.model(batch)


@pytest.mark.parametrize("matched", [False, True])
def test_bank_and_test_bn_statistics(monkeypatch, matched):
    """Seule la variante corrigée traite la banque et la référence dans le même espace."""
    extractor = ToyExtractor()
    monkeypatch.setattr(bn, "Extractor", lambda: extractor)
    make = lambda n, role: [SimpleNamespace(image_id=f"{role}/{i}", label=0) for i in range(n)]
    cohort = (make(2, "bank"), make(20, "target"), make(30, "calib"), make(2, "test"))
    monkeypatch.setattr(bn, "cohort", lambda *args: cohort)
    monkeypatch.setattr(bn, "conditions_for", lambda name: conditions_for(name)[:2])

    def shifted(samples, model, condition, seed, preprocess):
        assert samples == cohort[1]
        offset = 3.0 if condition == REFERENCE else 9.0
        return [torch.arange(4, dtype=torch.float32).reshape(1, 2, 2) + offset] * len(samples)

    monkeypatch.setattr(bn, "_shifted", shifted)
    stats = []

    def snapshot():
        assert not extractor.model.training
        stats.append((extractor.model.running_mean.item(), extractor.model.running_var.item()))

    def bank(samples, model, fraction, seed):
        assert samples == cohort[0] and fraction == 0.1 and seed == 0
        snapshot()
        return [0]

    def score(samples, bank, model, condition, seed):
        assert samples == cohort[2] + cohort[3]
        snapshot()
        return np.zeros(len(samples)), None

    monkeypatch.setattr(bn, "build_bank", bank)
    monkeypatch.setattr(bn, "score_images", score)
    scores, cfg = bn.run(None, "bottle", 0, matched)
    assert stats[0] == (stats[1] if matched else (0.0, 1.0))
    assert stats[1][0] == 4.5 and stats[2][0] == 10.5
    assert extractor.model.running_mean.item() == 0.0
    assert set(scores.method) == {"batchnorm_matched" if matched else "batchnorm"}
    assert len(scores) == 64
    assert set(cfg["adaptation_ids"]).isdisjoint(scores.image_id)


def test_exception_restores_bn():
    extractor = ToyExtractor()
    with pytest.raises(RuntimeError, match="simulée"):
        with bn.adapted_batchnorm(extractor, torch.randn(20, 1, 2, 2)):
            raise RuntimeError("Erreur simulée")
    assert extractor.model.running_mean.item() == 0.0
    assert extractor.model.running_var.item() == 1.0
    assert extractor.model.momentum == 0.1 and not extractor.model.training
    assert extractor.model.num_batches_tracked.item() == 0


@pytest.fixture(scope="module")
def paired_scores():
    adaptation = [f"target/{i}" for i in range(20)]
    held = [f"calib/{i}" for i in range(30)]
    cfg = dict(category="bottle", seed=0, draw=0, n_target=20, source_bn="reference",
               backbone="wide_resnet50_2_IMAGENET1K_V1", coreset_fraction=0.1,
               method="batchnorm_matched", bank_vectors=78, bank_ids=["bank/0"],
               adaptation_ids=adaptation, threshold_ids=held)
    rows = []
    for method in ("batchnorm", "batchnorm_matched", "vanilla", "b2a", "b2b"):
        for cond in conditions_for("test"):
            base = dict(category="bottle", method=method, seed=0, n_target=20, draw=0,
                        condition=cond.name)
            extra = adaptation if method in {"vanilla", "b2b"} else []
            for i, name in enumerate(held + extra):
                value = i if cond == REFERENCE else i + 100
                rows.append(dict(**base, image_id=name, label=0, role="calib", score=value))
            for i, value in enumerate([27, 28, 29, 26]):
                rows.append(dict(**base, image_id=f"test/{i}", label=int(i >= 2),
                                 role="test", score=value))
    frame = pd.DataFrame(rows)
    ref = frame[frame.method.isin(["vanilla", "b2a", "b2b"])]
    return dict(category="bottle", reference=ref, historical=frame[frame.method == "batchnorm"],
                matched=frame[frame.method == "batchnorm_matched"], cfg=cfg,
                adapter_ids=adaptation, bank_size=78)


def test_held_out_reference_threshold_and_grouping(paired_scores):
    table = comparison(**paired_scores)
    assert len(table) == 80
    assert (table.threshold == 27).all()  # 28e valeur des 30 scores [0, 29] en référence
    assert (table.fpr == 0.5).all() and (table.tpr == 0.5).all()
    assert (table.delta_vs_vanilla == 0).all()
    summary = summarize(table)
    assert len(summary) == 10
    assert (summary.loc[summary.reference, "tp"] == 1).all()
    assert (summary.loc[~summary.reference, "tp"] == 15).all()
    assert (summary.pooled_precision == 0.5).all()


def test_paired_bootstrap_uses_same_pieces_across_lighting(tmp_path, monkeypatch, paired_scores):
    monkeypatch.setattr(analysis, "DINO_CATEGORIES", ("bottle",))
    args = deepcopy(paired_scores)
    historical, matched = tmp_path / "sp6_batchnorm_bottle", tmp_path / "matched" / "bottle"
    historical.mkdir()
    matched.mkdir(parents=True)
    args["historical"].to_parquet(historical / "scores.parquet", index=False)
    scores = args["matched"]
    # Toutes les pièces deviennent ex æquo en éclairage perturbé (AUROC = 50 %).
    scores.loc[(scores.role == "test") & (scores.condition != "reference"), "score"] = 30
    scores.to_parquet(matched / "scores.parquet", index=False)
    table = comparison(**args)
    result = analysis.bank_effect(tmp_path, matched.parent, table, n_boot=100)
    assert (result.loc[result.reference, ["delta_points", "low_points", "high_points"]] == 0).all().all()
    effects = result[~result.reference].set_index("metric")
    np.testing.assert_allclose(effects.delta_points, [0, 50, 50])
    assert effects.loc["tpr", "low_points"] == 0 and effects.loc["tpr", "high_points"] == 100


@pytest.mark.parametrize("problem", ["overlap", "bank_size", "missing", "duplicate", "label", "nan"])
def test_reject_invalid_pairing(paired_scores, problem):
    args = deepcopy(paired_scores)
    frame = args["matched"]
    if problem == "overlap":
        args["cfg"]["bank_ids"][0] = "calib/0"
    elif problem == "bank_size":
        args["cfg"]["bank_vectors"] += 1
    elif problem == "missing":
        args["matched"] = frame.iloc[:-1]
    elif problem == "duplicate":
        args["matched"] = pd.concat([frame, frame.iloc[-1:]])
    elif problem == "label":
        frame.loc[frame.index[-1], "label"] = 0
    elif problem == "nan":
        frame.loc[frame.index[-1], "score"] = np.nan
    with pytest.raises(ValueError):
        comparison(**args)

"""Contrôles de livraison sans chargement des modèles."""
from pathlib import Path

import pytest

from lightshift.eval.verify_results import check_coverage


def test_release_includes_required_campaigns():
    check_coverage(Path(__file__).resolve().parents[1] / "results")


def test_missing_campaign_or_device_is_not_ignored(tmp_path):
    for name in ("qr6", "dino_b0", "ablation_severity2", "dino_severity2"):
        for category in ("bottle", "capsule", "carpet"):
            path = tmp_path / "complements" / (name + "_s0") / category
            path.mkdir(parents=True)
            (path / "config.json").touch()
    with pytest.raises(ValueError, match="cout_bottle_cpu"):
        check_coverage(tmp_path)
    for name in ("cpu", "gpu", "rtx3060ti"):
        folder = tmp_path / f"cout_bottle_{name}"
        folder.mkdir()
        (folder / "resume.csv").touch()
    check_coverage(tmp_path)
    (tmp_path / "complements" / "qr6_s0").rename(tmp_path / "hidden")
    with pytest.raises(ValueError, match="qr6_s0"):
        check_coverage(tmp_path)

"""Vérifications statiques des notebooks et contrôle de cartes factices, sans modèle."""
import hashlib
import io
import json
import runpy
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lightshift.eval.efficientad_diagnostic import validate
from lightshift.eval.merge_ablations import CAMPAIGN, REMOTE, merge

ROOT = Path(__file__).resolve().parents[1]


def test_private_notebooks_only_package_project_code(monkeypatch):
    ns = runpy.run_path(str(ROOT / "notebooks" / "prepare_audit.py"))
    package = ns["bundle"]()
    assert package == ns["bundle"]()
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        assert "lightshift/eval/efficientad_diagnostic.py" in archive.namelist()
        for member in archive.namelist():
            if member != "LICENSE":
                assert member.startswith("lightshift/") and member.endswith(".py")
                compile(archive.read(member), member, "exec")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    for job in ("ablation", "target_bank", "efficientad", "ad2"):
        nb = ns["notebook"](job, package)
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        with pytest.raises(RuntimeError, match="Kaggle"):
            exec(cells[0], {})
        assert "manifest.json" in cells[-1]
        assert ("70000" in cells[2]) == (job == "efficientad")


def test_bottle_diagnostic_requires_matching_maxima(tmp_path):
    # Ce test utilise des cartes constantes fictives. Il ne reconstruit aucune carte historique.
    source, = (ROOT / "results" / "efficientad_sp6" / "bottle").rglob("scores.parquet")
    for name in ("scores.parquet", "config.json"):
        shutil.copyfile(source.parent / name, tmp_path / name)
    frame = pd.read_parquet(source)
    test = frame[frame.role == "test"]
    for (condition, kind), group in test.groupby(["condition", test.image_id.str.split("/").str[2]]):
        folder = tmp_path / "maps" / condition
        folder.mkdir(parents=True, exist_ok=True)
        row = group.iloc[0]
        np.savez_compressed(folder / f"{kind}.npz", image_id=row.image_id,
                            anomaly_map=np.full((256, 256), row.score))
    table, selected = validate(tmp_path)
    assert len(table) == 16 and len(selected) == 4
    assert table.set_index("condition").at["reference", "auroc"] == pytest.approx(100.)
    np.savez_compressed(tmp_path / "maps" / "reference" / "good.npz", image_id=selected["good"],
                        anomaly_map=np.full((256, 256), 1234.))
    with pytest.raises(AssertionError):
        validate(tmp_path)


def test_merge_preserves_originals_and_refuses_corruption(tmp_path):
    # Fixtures temporaires à étiquettes renommées, jamais publiées comme mesures.
    previous = ROOT / "results" / "complements" / CAMPAIGN
    kaggle = tmp_path / "kaggle"
    out = tmp_path / "consolidated"
    manifest = {"job": "ablation", "files": {}}
    for category in REMOTE:
        dest = kaggle / CAMPAIGN / category
        dest.mkdir(parents=True)
        original = previous / "bottle"
        table = pd.read_parquet(original / "scores.parquet")
        table["category"] = category
        table["image_id"] = table.image_id.str.replace("bottle/", category + "/", regex=False)
        table.to_parquet(dest / "scores.parquet", index=False)
        config = json.loads((original / "config.json").read_text().replace("bottle/", category + "/"))
        config["sha256_scores"] = hashlib.sha256((dest / "scores.parquet").read_bytes()).hexdigest()
        (dest / "config.json").write_text(json.dumps(config))
        text = (original / "comparison.csv").read_text().replace("bottle,", category + ",")
        (dest / "comparison.csv").write_text(text)
        for path in dest.iterdir():
            manifest["files"][path.relative_to(kaggle).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (kaggle / "manifest.json").write_text(json.dumps(manifest))
    merge(previous, kaggle, out)
    assert len(pd.read_csv(out / "comparison.csv")) == 432
    with pytest.raises(FileExistsError):
        merge(previous, kaggle, out)
    (kaggle / CAMPAIGN / "carpet" / "scores.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Empreinte"):
        merge(previous, kaggle, tmp_path / "other")
    assert not (tmp_path / "other").exists()

"""Consolide deux catégories historiques et quatre nouvelles dans un dossier neuf."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from lightshift.eval.complements_summary import regenerate
from lightshift.eval.sp5 import DINO_CATEGORIES

CAMPAIGN = "ablation_severity2_s0"
LOCAL = {"bottle", "capsule"}
REMOTE = set(DINO_CATEGORIES) - LOCAL
FILES = ("scores.parquet", "comparison.csv", "config.json")
FIELDS = ("protocol", "seed", "batch_size", "backbone", "conditions", "coreset_percent",
          "b1_families", "alpha")


def merge(previous, kaggle, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((kaggle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["job"] != "ablation":
        raise ValueError("Manifeste inattendu")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / CAMPAIGN
        reference = None
        for source, expected in ((previous, LOCAL), (kaggle / CAMPAIGN, REMOTE)):
            if {p.parent.name for p in source.glob("*/config.json")} != expected:
                raise ValueError(f"Catégories inattendues dans {source}, attendu {sorted(expected)}")
            for cat in sorted(expected):
                dest = stage / cat
                dest.mkdir(parents=True)
                for name in FILES:
                    src = source / cat / name
                    if cat in REMOTE:
                        digest = hashlib.sha256(src.read_bytes()).hexdigest()
                        if digest != manifest["files"][f"{CAMPAIGN}/{cat}/{name}"]:
                            raise ValueError(f"Empreinte incorrecte pour {cat}/{name}")
                    shutil.copyfile(src, dest / name)
                config = json.loads((dest / "config.json").read_text(encoding="utf-8"))
                key = [config[k] for k in FIELDS]
                if reference is None:
                    reference = key
                if key != reference or key[:3] != ["wrn_ablations_v1", 0, 4]:
                    raise ValueError(f"Protocole incompatible pour {cat}")
        data, _ = regenerate(stage)
        if data.groupby("category").size().to_dict() != dict.fromkeys(DINO_CATEGORIES, 72):
            raise ValueError("432 comparaisons attendues")
        shutil.copyfile(kaggle / "manifest.json", stage / "manifest_kaggle.json")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("kaggle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    merge(args.previous, args.kaggle, args.output)
    print("432 comparaisons vérifiées dans", args.output)

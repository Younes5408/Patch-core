"""Vérifie les cartes de la réplication bottle et produit une planche privée sur Kaggle."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lightshift.data.shifts import conditions_for

KINDS = ("good", "broken_large", "broken_small", "contamination")
DISPLAY = ("reference", "shading_0.7", "contrast_0.3")


def validate(directory):
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (cfg["category"], cfg["steps"], cfg["seed"], cfg["model"]) != ("bottle", 70000, 0, "small"):
        raise ValueError("Configuration inattendue pour la réplication")
    scores = pd.read_parquet(directory / "scores.parquet")
    expected = {c.name for c in conditions_for("test")}
    if (len(scores) != 1728 or scores.duplicated(["image_id", "condition"]).any()
            or not np.isfinite(scores.score).all() or set(scores.condition) != expected
            or set(scores.category) != {"bottle"} or set(scores.method) != {"efficientad"}
            or set(scores.seed) != {0} or set(scores.role) != {"calib", "test"}):
        raise ValueError("Grille de scores invalide")
    ref = scores[(scores.role == "test") & (scores.condition == "reference")]
    labels = ref.set_index("image_id").label.to_dict()
    cal = set(cfg["threshold_ids"])
    if len(labels) != 83 or sum(labels.values()) != 63 or len(cal) != 25 or cal.intersection(labels):
        raise ValueError("Découpage bottle invalide")
    selected = {}
    records = []
    for cond, frame in scores.groupby("condition"):
        test = frame[frame.role == "test"].set_index("image_id")
        normals = frame[frame.role == "calib"]
        if test.label.to_dict() != labels or set(normals.image_id) != cal or not normals.label.eq(0).all():
            raise ValueError(f"Découpage modifié sous {cond}")
        for kind in KINDS:
            with np.load(directory / "maps" / cond / f"{kind}.npz", allow_pickle=False) as saved:
                image_id = saved["image_id"].item()
                values = saved["anomaly_map"]
            if (image_id not in labels or not image_id.startswith(f"bottle/test/{kind}/")
                    or selected.setdefault(kind, image_id) != image_id
                    or values.shape != (256, 256) or not np.isfinite(values).all()):
                raise ValueError(f"Carte ou identifiant invalide sous {cond} pour {kind}")
            np.testing.assert_allclose(values.max(), test.loc[image_id, "score"], atol=1e-6)
        records.append({"condition": cond, "auroc": 100 * roc_auc_score(test.label, test.score)})
    return pd.DataFrame(records), selected


def plot(directory, root, selected):
    from matplotlib import pyplot as plt
    from torchvision.transforms.functional import resize
    from lightshift.data.loading import load_image
    from lightshift.data.shifts import apply_shift, image_seed

    conditions = {c.name: c for c in conditions_for("test")}
    fig, axes = plt.subplots(len(KINDS), len(DISPLAY) * 2, figsize=(15, 10), layout="constrained")
    for i, kind in enumerate(KINDS):
        image_id = selected[kind]
        image = load_image(root / (image_id + ".png"))
        maps = []
        for name in DISPLAY:
            with np.load(directory / "maps" / name / f"{kind}.npz", allow_pickle=False) as archive:
                maps.append(archive["anomaly_map"])
        for j, name in enumerate(DISPLAY):
            c = conditions[name]
            shifted = apply_shift(image, c, image_seed(0, c, image_id))
            left, right = axes[i, 2*j:2*j+2]
            left.imshow(resize(shifted, [256, 256], antialias=True).permute(1, 2, 0).numpy())
            left.set_title(f"{kind} / {name}", fontsize=9)
            right.imshow(maps[j], cmap="inferno", vmin=np.min(maps), vmax=np.max(maps))
            right.set_title(f"Score {maps[j].max():.4f}", fontsize=9)
            left.axis("off")
            right.axis("off")
    fig.suptitle("EfficientAD-S • Réplication bottle • Échelle de couleur commune à chaque ligne")
    fig.savefig(directory / "diagnostic_prive.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    summary, ids = validate(args.directory)
    summary.to_csv(args.directory / "auroc_replication.csv", index=False)
    if args.images:
        plot(args.directory, args.images, ids)
    print(summary.to_string(index=False))

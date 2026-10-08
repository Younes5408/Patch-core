"""Index d'une catégorie MVTec AD (arborescence officielle)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    image_id: str
    path: Path
    split: str
    label: int
    defect_type: str
    mask_path: Path | None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def index_category(root: Path | str, category: str) -> list[Sample]:
    """Liste les images d'une catégorie : entraînement (normales) puis test, dans un ordre stable."""
    base = Path(root) / category
    train_dir = base / "train" / "good"
    test_dir = base / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Catégorie MVTec AD introuvable ou incomplète : {base} (attendu : train/good et test/<type>)"
        )
    samples = [
        Sample(f"{category}/train/good/{p.stem}", p, "train", 0, "good", None)
        for p in _images(train_dir)
    ]
    if not samples:
        raise FileNotFoundError(f"Aucune image d'entraînement dans {train_dir}")
    for defect_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
        defect = defect_dir.name
        for p in _images(defect_dir):
            mask = None
            if defect != "good":
                mask = base / "ground_truth" / defect / f"{p.stem}_mask.png"
                if not mask.is_file():
                    raise FileNotFoundError(f"Masque manquant pour {p} : {mask}")
            samples.append(
                Sample(f"{category}/test/{defect}/{p.stem}", p, "test", int(defect != "good"), defect, mask)
            )
    return samples

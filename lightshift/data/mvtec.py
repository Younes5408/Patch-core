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
    bs = Path(root) / category
    trd = bs / "train" / "good"
    ted = bs / "test"
    if not trd.is_dir() or not ted.is_dir():
        raise FileNotFoundError(
            f"Catégorie MVTec AD introuvable ou incomplète : {bs} (attendu : train/good et test/<type>)"
        )
    out = [Sample(f"{category}/train/good/{p.stem}", p, "train", 0, "good", None) for p in _images(trd)]
    if not out:
        raise FileNotFoundError(f"Aucune image d'entraînement dans {trd}")
    for dd in sorted(d for d in ted.iterdir() if d.is_dir()):
        dt = dd.name
        for p in _images(dd):
            mk = None
            if dt != "good":
                mk = bs / "ground_truth" / dt / f"{p.stem}_mask.png"
                if not mk.is_file():
                    raise FileNotFoundError(f"Masque manquant pour {p} : {mk}")
            out.append(Sample(f"{category}/test/{dt}/{p.stem}", p, "test", int(dt != "good"), dt, mk))
    return out

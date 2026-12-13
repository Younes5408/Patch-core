"""Préparer localement les cartes pour le vérificateur MVTec AD 2. Aucun envoi."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from lightshift.config import RunConfig
from lightshift.eval.ad2_data import CATEGORIES
from lightshift.eval.ad2_public import METHODS, SEED, SIZE, fit, prepare
from lightshift.features.extractor import Extractor
from lightshift.pipeline import score_images


def write_maps(destination: Path, category: str, sample, scores: np.ndarray, threshold: float) -> None:
    """Format attendu par check_and_prepare_data_for_upload.py de MVTec."""
    import tifffile

    if sample.label != -1 or sample.split not in {"test_private", "test_private_mixed"}:
        raise ValueError("Seules les images des deux lots privés sont acceptées")
    if scores.shape != (SIZE, SIZE) or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError(f"Carte ou seuil incorrect pour {sample.image_id}")
    if np.abs(scores).max() > np.finfo(np.float16).max:
        raise ValueError(f"Carte hors plage float16 pour {sample.image_id}")
    rel = Path(category) / sample.split / sample.path.stem
    continuous = destination / "anomaly_images" / rel.with_suffix(".tiff")
    binary = destination / "anomaly_images_thresholded" / rel.with_suffix(".png")
    continuous.parent.mkdir(parents=True, exist_ok=True)
    binary.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(continuous, scores.astype(np.float16), metadata=None)
    Image.fromarray((scores > threshold).astype(np.uint8) * 255).save(binary)


@torch.inference_mode()
def export(data_root: Path, destination: Path, method: str, device=None) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "maps"
        extractor = Extractor(device=device)
        extractor.resize = extractor.crop = SIZE
        for category in CATEGORIES:
            print(f"Cartes privées {category} / {method} sur {extractor.device}", flush=True)
            with TemporaryDirectory(dir=work) as cache:
                splits = prepare(data_root / category, Path(cache), private=True)
                config = RunConfig("mvtec_ad2_private", str(data_root), (category,), seed=SEED)
                bank, transform, limits = fit(method, extractor, config, splits["train"], splits["validation"])
                for split in ("test_private", "test_private_mixed"):
                    samples = splits[split]
                    for offset in range(0, len(samples), config.batch_size):
                        batch = samples[offset:offset + config.batch_size]
                        _, maps = score_images(batch, bank, extractor, feature_transform=transform)
                        for sample, score in zip(batch, maps, strict=True):
                            write_maps(stage, category, sample, score, limits["pixel"])
                del bank, transform
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Dossier complet, lots privés inclus")
    parser.add_argument("--output", type=Path, required=True, help="Nouveau dossier pour une seule méthode")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--device", help="cpu, cuda ou cuda:N")
    args = parser.parse_args()
    try:
        import tifffile  # noqa: F401
    except ImportError:
        parser.error("Export de cartes privées : installer le paquet optionnel tifffile")
    export(args.data_root, args.output, args.method, args.device)
    print(f"Cartes locales dans {args.output}. Vérifier avec le script officiel MVTec avant tout envoi.")


if __name__ == "__main__":
    main()

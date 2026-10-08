"""Fixtures partagées : mini-catégorie MVTec synthétique et extracteur factice."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image


def make_toy_category(root, category="toy", n_train=12, n_good=4, n_defect=4, size=256, seed=0) -> Path:
    """Écrit une catégorie au format MVTec AD : texture régulière, défaut = carré rouge de 48 px."""
    rng = np.random.default_rng(seed)
    base = Path(root) / category
    yy, xx = np.mgrid[0:size, 0:size]
    pattern = 0.5 + 0.2 * np.sin(xx / 6.0) * np.cos(yy / 9.0)

    def normal():
        img = np.stack([pattern * 0.9, pattern, pattern * 0.8], axis=-1)
        return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)

    def save(img, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((img * 255).astype(np.uint8)).save(path)

    for i in range(n_train):
        save(normal(), base / "train" / "good" / f"{i:03d}.png")
    for i in range(n_good):
        save(normal(), base / "test" / "good" / f"{i:03d}.png")
    for i in range(n_defect):
        img = normal()
        top, left = rng.integers(48, 160, size=2)
        img[top:top + 48, left:left + 48] = (0.9, 0.1, 0.1)
        save(img, base / "test" / "blob" / f"{i:03d}.png")
        mask = np.zeros((size, size))
        mask[top:top + 48, left:left + 48] = 1.0
        save(mask, base / "ground_truth" / "blob" / f"{i:03d}_mask.png")
    return base


@pytest.fixture
def toy_root(tmp_path) -> Path:
    make_toy_category(tmp_path)
    return tmp_path


class FakeExtractor:
    """Remplace le backbone : cartes obtenues par moyenne locale des pixels, sans poids à charger."""

    device = torch.device("cpu")

    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"layer2": F.avg_pool2d(images, 8), "layer3": F.avg_pool2d(images, 16)}


@pytest.fixture
def fake_extractor() -> FakeExtractor:
    return FakeExtractor()

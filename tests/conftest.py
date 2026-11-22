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
    rg = np.random.default_rng(seed)
    bs = Path(root) / category
    yy, xx = np.mgrid[0:size, 0:size]
    pt = 0.5 + 0.2 * np.sin(xx / 6.0) * np.cos(yy / 9.0)

    def nrm():
        im = np.stack([pt * 0.9, pt, pt * 0.8], axis=-1)
        return np.clip(im + rg.normal(0, 0.02, im.shape), 0, 1)

    def sv(im, p):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((im * 255).astype(np.uint8)).save(p)

    for i in range(n_train):
        sv(nrm(), bs / "train" / "good" / f"{i:03d}.png")
    for i in range(n_good):
        sv(nrm(), bs / "test" / "good" / f"{i:03d}.png")
    for i in range(n_defect):
        im = nrm()
        t, l = rg.integers(48, 160, size=2)
        im[t:t + 48, l:l + 48] = (0.9, 0.1, 0.1)
        sv(im, bs / "test" / "blob" / f"{i:03d}.png")
        mk = np.zeros((size, size))
        mk[t:t + 48, l:l + 48] = 1.0
        sv(mk, bs / "ground_truth" / "blob" / f"{i:03d}_mask.png")
    return bs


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

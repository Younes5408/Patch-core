"""Chargement des images et des masques au format d'entrée de PatchCore."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

CROP = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: Path | str, resize: int = 256, crop: int = CROP) -> torch.Tensor:
    """Image RVB en flottants [3, crop, crop] dans [0, 1] : petit côté à `resize`, recadrage central."""
    with Image.open(path) as im:
        im = TF.center_crop(TF.resize(im.convert("RGB"), resize), crop)
        return TF.to_tensor(im)


def load_mask(path: Path | str | None, resize: int = 256, crop: int = CROP) -> torch.Tensor:
    """Masque booléen [crop, crop], traité comme l'image puis binarisé à 0,5 ; vide si path est None."""
    if path is None:
        return torch.zeros(crop, crop, dtype=torch.bool)
    with Image.open(path) as im:
        im = TF.center_crop(TF.resize(im.convert("L"), resize), crop)
        return TF.to_tensor(im)[0] > 0.5


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Normalisation ImageNet d'un lot [B, 3, H, W] dans [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std

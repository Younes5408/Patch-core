"""Décalages photométriques contrôlés, déterministes par image."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

TEST_PARAMS: dict[str, tuple[float, ...]] = {
    "gamma": (1.5, 2.0, 3.0),
    "brightness": (1.25, 1.5, 2.0),
    "contrast": (0.7, 0.5, 0.3),
    "color_temp": (0.1, 0.2, 0.3),
    "shading": (0.3, 0.5, 0.7),
}
VALIDATION_PARAMS: dict[str, tuple[float, ...]] = {
    "gamma": (1.25, 2.5),
    "brightness": (1.35, 1.75),
    "contrast": (0.6, 0.4),
    "color_temp": (0.15, 0.25),
    "shading": (0.4, 0.6),
}
FAMILIES = tuple(TEST_PARAMS)


@dataclass(frozen=True)
class Condition:
    family: str
    param: float = 0.0

    @property
    def name(self) -> str:
        return "reference" if self.family == "reference" else f"{self.family}_{self.param:g}"


REFERENCE = Condition("reference")


def conditions_for(name: str) -> list[Condition]:
    """« reference » : la référence seule ; « test » et « validation » : référence puis conditions décalées."""
    if name == "reference":
        return [REFERENCE]
    table = {"test": TEST_PARAMS, "validation": VALIDATION_PARAMS}.get(name)
    if table is None:
        raise ValueError(f"Jeu de conditions inconnu : {name!r}")
    return [REFERENCE] + [Condition(family, p) for family, params in table.items() for p in params]


def image_seed(global_seed: int, condition: Condition, image_id: str) -> int:
    """Graine propre à une image, stable d'un processus à l'autre (contrairement à hash())."""
    key = f"{global_seed}|{condition.family}|{condition.param!r}|{image_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def _ramp(height: int, width: int, seed: int) -> torch.Tensor:
    """Rampe linéaire dans [0, 1] le long d'une direction tirée de la graine."""
    theta = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item() * 2 * math.pi
    ys = torch.linspace(-1, 1, height).view(-1, 1)
    xs = torch.linspace(-1, 1, width).view(1, -1)
    proj = xs * math.cos(theta) + ys * math.sin(theta)
    return (proj - proj.min()) / (proj.max() - proj.min())


def apply_shift(image: torch.Tensor, condition: Condition, seed: int = 0) -> torch.Tensor:
    """Applique un décalage à une image RVB en flottants [3, H, W] dans [0, 1] ; résultat borné à [0, 1]."""
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError(f"Image attendue : flottants [3, H, W], reçu {tuple(image.shape)} {image.dtype}")
    family, p = condition.family, condition.param
    if family == "reference":
        out = image.clone()
    elif family == "gamma":
        out = image.clamp(0, 1) ** p
    elif family == "brightness":
        out = image * p
    elif family == "contrast":
        mean = image.mean()
        out = mean + p * (image - mean)
    elif family == "color_temp":
        gains = torch.tensor([1 + p, 1.0, 1 - p], dtype=image.dtype, device=image.device)
        out = image * gains.view(3, 1, 1)
    elif family == "shading":
        out = image * (1 - p * _ramp(image.shape[1], image.shape[2], seed).to(image))
    else:
        raise ValueError(f"Famille de décalage inconnue : {family!r}")
    return out.clamp(0, 1)

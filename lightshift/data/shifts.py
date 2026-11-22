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
    tb = {"test": TEST_PARAMS, "validation": VALIDATION_PARAMS}.get(name)
    if tb is None:
        raise ValueError(f"Jeu de conditions inconnu : {name!r}")
    return [REFERENCE] + [Condition(f, p) for f, ps in tb.items() for p in ps]


def image_seed(global_seed: int, condition: Condition, image_id: str) -> int:
    """Graine propre à une image, stable d'un processus à l'autre (contrairement à hash())."""
    k = f"{global_seed}|{condition.family}|{condition.param!r}|{image_id}".encode()
    return int.from_bytes(hashlib.sha256(k).digest()[:8], "big") >> 1


def _ramp(height: int, width: int, seed: int) -> torch.Tensor:
    """Rampe linéaire dans [0, 1] le long d'une direction tirée de la graine."""
    th = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item() * 2 * math.pi
    ys = torch.linspace(-1, 1, height).view(-1, 1)
    xs = torch.linspace(-1, 1, width).view(1, -1)
    pj = xs * math.cos(th) + ys * math.sin(th)
    return (pj - pj.min()) / (pj.max() - pj.min())


def apply_shift(image: torch.Tensor, condition: Condition, seed: int = 0) -> torch.Tensor:
    """Applique un décalage à une image RVB en flottants [3, H, W] dans [0, 1] ; résultat borné à [0, 1]."""
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError(f"Image attendue : flottants [3, H, W], reçu {tuple(image.shape)} {image.dtype}")
    f, p = condition.family, condition.param
    if f == "reference":
        o = image.clone()
    elif f == "gamma":
        o = image.clamp(0, 1) ** p
    elif f == "brightness":
        o = image * p
    elif f == "contrast":
        mu = image.mean()
        o = mu + p * (image - mu)
    elif f == "color_temp":
        g = torch.tensor([1 + p, 1.0, 1 - p], dtype=image.dtype, device=image.device)
        o = image * g.view(3, 1, 1)
    elif f == "shading":
        o = image * (1 - p * _ramp(image.shape[1], image.shape[2], seed).to(image))
    else:
        raise ValueError(f"Famille de décalage inconnue : {f!r}")
    return o.clamp(0, 1)

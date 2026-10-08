"""Agrégation locale des cartes en descripteurs de patchs (PatchCore, Roth et al. 2022)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def patch_embeddings(features: dict[str, torch.Tensor], dim: int = 1024,
                     patch_size: int = 3) -> tuple[torch.Tensor, tuple[int, int]]:
    """{couche: [B, C, h, w]} -> descripteurs [B, H*W, dim] et grille (H, W).

    La première couche fixe la grille ; les suivantes y sont ramenées en bilinéaire. Chaque couche
    est réduite à `dim` par moyenne adaptative sur le voisinage déplié, puis les couches sont
    fusionnées à `dim`. La réduction précède l'interpolation : les deux opérations sont linéaires
    et agissent sur des axes différents, le résultat est donc celui de l'implémentation officielle,
    pour une mémoire bien moindre.
    """
    if not features:
        raise ValueError("Aucune carte de caractéristiques")
    maps = list(features.values())
    batch, grid = maps[0].shape[0], tuple(maps[0].shape[-2:])
    pooled = []
    for fmap in maps:
        b, c, h, w = fmap.shape
        patches = F.unfold(fmap, kernel_size=patch_size, stride=1, padding=(patch_size - 1) // 2)
        patches = patches.transpose(1, 2).reshape(b * h * w, 1, c * patch_size * patch_size)
        layer = F.adaptive_avg_pool1d(patches, dim).reshape(b, h, w, dim).permute(0, 3, 1, 2)
        if (h, w) != grid:
            layer = F.interpolate(layer, size=grid, mode="bilinear", align_corners=False)
        pooled.append(layer.permute(0, 2, 3, 1).reshape(batch * grid[0] * grid[1], dim))
    stacked = torch.stack(pooled, dim=1).reshape(len(pooled[0]), 1, -1)
    merged = F.adaptive_avg_pool1d(stacked, dim).reshape(batch, grid[0] * grid[1], dim)
    return merged, grid

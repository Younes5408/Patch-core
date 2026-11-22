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
    fm = list(features.values())
    B, gd = fm[0].shape[0], tuple(fm[0].shape[-2:])
    pl = []
    for m in fm:
        b, c, h, w = m.shape
        u = F.unfold(m, kernel_size=patch_size, stride=1, padding=(patch_size - 1) // 2)
        u = u.transpose(1, 2).reshape(b * h * w, 1, c * patch_size * patch_size)
        ly = F.adaptive_avg_pool1d(u, dim).reshape(b, h, w, dim).permute(0, 3, 1, 2)
        if (h, w) != gd:
            ly = F.interpolate(ly, size=gd, mode="bilinear", align_corners=False)
        pl.append(ly.permute(0, 2, 3, 1).reshape(B * gd[0] * gd[1], dim))
    st = torch.stack(pl, dim=1).reshape(len(pl[0]), 1, -1)
    return F.adaptive_avg_pool1d(st, dim).reshape(B, gd[0] * gd[1], dim), gd

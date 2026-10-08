"""Banque mémoire : scores de patch par plus proche voisin, score image, cartes d'anomalie."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


class MemoryBank:
    def __init__(self, bank: torch.Tensor):
        if bank.ndim != 2 or len(bank) == 0:
            raise ValueError(f"Banque attendue : [M, D] non vide, reçu {tuple(bank.shape)}")
        self.bank = bank

    def __len__(self) -> int:
        return len(self.bank)

    @torch.no_grad()
    def patch_scores(self, queries: torch.Tensor, max_elems: int = 50_000_000) -> torch.Tensor:
        """Distance euclidienne de chaque descripteur [N, D] à son plus proche voisin dans la banque.

        La recherche se fait par blocs pour borner la mémoire ; la distance au voisin trouvé est
        ensuite recalculée directement, ce qui évite l'erreur d'annulation du produit matriciel.
        """
        step = max(1, max_elems // len(self.bank))
        out = []
        for i in range(0, len(queries), step):
            q = queries[i:i + step].to(self.bank)
            nearest = torch.cdist(q, self.bank).argmin(dim=1)
            out.append((q - self.bank[nearest]).norm(dim=1))
        return torch.cat(out)


def image_scores(patch_scores: torch.Tensor) -> torch.Tensor:
    """[B, N] -> [B] : maximum des scores de patch de chaque image."""
    return patch_scores.max(dim=1).values


def anomaly_maps(patch_scores: torch.Tensor, grid: tuple[int, int], out_size: int = 224,
                 sigma: float = 4.0) -> np.ndarray:
    """[B, N] -> cartes [B, out_size, out_size] : suréchantillonnage bilinéaire puis lissage gaussien."""
    maps = patch_scores.reshape(patch_scores.shape[0], 1, *grid).float()
    maps = F.interpolate(maps, size=(out_size, out_size), mode="bilinear", align_corners=False)
    maps = maps[:, 0].cpu().numpy()
    return np.stack([ndimage.gaussian_filter(m, sigma=sigma) for m in maps])

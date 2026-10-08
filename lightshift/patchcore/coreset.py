"""Sous-échantillonnage par k-centres glouton (coreset de PatchCore)."""
from __future__ import annotations

import math

import torch
from tqdm import tqdm


def greedy_coreset(features: torch.Tensor, fraction: float, seed: int,
                   proj_dim: int = 128, n_start: int = 10) -> torch.Tensor:
    """Indices de max(1, int(N * fraction)) descripteurs couvrant au mieux l'ensemble.

    À chaque pas, on retient le descripteur le plus éloigné de ceux déjà retenus. Les distances
    sont calculées après projection aléatoire à `proj_dim` dimensions, comme dans l'article.
    """
    n, d = features.shape
    if n == 0:
        raise ValueError("Aucun descripteur à sous-échantillonner")
    if not 0 < fraction <= 1:
        raise ValueError(f"Fraction de coreset hors de ]0, 1] : {fraction}")
    if fraction == 1:
        return torch.arange(n)
    n_select = max(1, int(n * fraction))
    gen = torch.Generator().manual_seed(seed)
    z = features
    if d > proj_dim:
        proj = torch.randn(d, proj_dim, generator=gen) / math.sqrt(proj_dim)
        z = features @ proj.to(features)
    squared = (z * z).sum(dim=1)

    def distance_to(index: int) -> torch.Tensor:
        return (squared + squared[index] - 2 * (z @ z[index])).clamp_min(0).sqrt()

    start = torch.randperm(n, generator=gen)[: min(n_start, n)].to(z.device)
    min_dist = torch.cdist(z, z[start]).mean(dim=1)
    selected = torch.empty(n_select, dtype=torch.long)
    for i in tqdm(range(n_select), desc="coreset", leave=False, disable=n_select < 5000):
        index = int(torch.argmax(min_dist))
        selected[i] = index
        min_dist = torch.minimum(min_dist, distance_to(index))
        min_dist[index] = -1.0  # un descripteur retenu ne peut plus l'être, même parmi des doublons
    return selected

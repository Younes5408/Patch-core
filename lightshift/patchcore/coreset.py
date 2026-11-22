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
    k = max(1, int(n * fraction))
    g = torch.Generator().manual_seed(seed)
    z = features
    if d > proj_dim:
        z = features @ (torch.randn(d, proj_dim, generator=g) / math.sqrt(proj_dim)).to(features)
    sq = (z * z).sum(dim=1)

    def dst(j: int) -> torch.Tensor:
        return (sq + sq[j] - 2 * (z @ z[j])).clamp_min(0).sqrt()

    st = torch.randperm(n, generator=g)[: min(n_start, n)].to(z.device)
    md = torch.cdist(z, z[st]).mean(dim=1)
    sel = torch.empty(k, dtype=torch.long)
    for i in tqdm(range(k), desc="coreset", leave=False, disable=k < 5000):
        j = int(torch.argmax(md))
        sel[i] = j
        md = torch.minimum(md, dst(j))
        md[j] = -1.0  # un descripteur retenu ne peut plus l'être, même parmi des doublons
    return sel

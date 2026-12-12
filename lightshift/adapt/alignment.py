"""SP3 : ajuster une transformation sur des cartes normales puis l'appliquer par couche."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

EPS = 1e-5


@dataclass
class Moments:
    mean: torch.Tensor
    std: torch.Tensor
    image_std: torch.Tensor
    covariance: torch.Tensor | None

    @cached_property
    def covariance_root(self):
        return _root(self.covariance, False)


def moments(maps: torch.Tensor, covariance: bool = False) -> Moments:
    """Statistiques de population et covariance Ledoit-Wolf, calculées en blocs float64."""
    if maps.ndim != 4 or maps.shape[0] == 0:
        raise ValueError("Cartes attendues : lot non vide [B,C,H,W]")
    image_means = maps.mean(dim=(-2, -1), dtype=torch.float64)
    mean = image_means.mean(0)
    count = maps.shape[0] * maps.shape[2] * maps.shape[3]
    variance_sum = torch.zeros_like(mean)
    image_std_sum = torch.zeros_like(mean)
    gram = mean.new_zeros((len(mean), len(mean))) if covariance else None
    fourth_sum = mean.new_zeros(())
    for block in maps.split(8):
        block = block.double()
        image_std_sum += block.std(dim=(-2, -1), correction=0).sum(0)
        rows = block.movedim(1, -1).reshape(-1, len(mean)) - mean
        squared = rows.square()
        variance_sum += squared.sum(0)
        if gram is not None:
            gram.addmm_(rows.T, rows)
            fourth_sum += squared.sum(1).square().sum()
    cov = None
    if gram is not None:
        empirical = gram / count
        target = torch.eye(len(mean), device=mean.device, dtype=mean.dtype) * empirical.diag().mean()
        delta = (empirical - target).square().sum()
        beta = (fourth_sum / count - empirical.square().sum()) / count
        shrink = (beta / delta.clamp_min(torch.finfo(delta.dtype).tiny)).clamp(0, 1)
        cov = torch.lerp(empirical, target, shrink)
    return Moments(mean, (variance_sum / count).sqrt(), image_std_sum / len(maps), cov)


def _root(cov: torch.Tensor, inverse: bool) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(cov)
    scales = values.clamp_min(EPS).rsqrt() if inverse else values.clamp_min(0).sqrt()
    return (vectors * scales) @ vectors.T


def alignment(source: dict[str, Moments], target: dict[str, Moments] | None, method: str):
    """Prépare les coefficients une fois ; l'appelable transforme ensuite des lots de cartes."""
    if method not in ('b2a', 'b2b', 'b2c'):
        raise ValueError(f"Méthode inconnue : {method}")
    if method != 'b2b' and not target:
        return lambda maps: maps
    matrices = {}
    if method == 'b2c':
        for key, src in source.items():
            matrices[key] = src.covariance_root @ _root(target[key].covariance, True)

    def transform(maps):
        result = {}
        for key, x in maps.items():
            src = source[key]
            mean = src.mean.to(x)[:, None, None]
            if method == 'b2b':
                var, mu = torch.var_mean(x, dim=(-2, -1), correction=0, keepdim=True)
                result[key] = (x - mu) * torch.rsqrt(var + EPS) * src.image_std.to(x)[:, None, None] + mean
            else:
                tgt = target[key]
                centered = x - tgt.mean.to(x)[:, None, None]
                if method == 'b2a':
                    scale = src.std * torch.rsqrt(tgt.std.square() + EPS)
                    result[key] = centered * scale.to(x)[:, None, None] + mean
                else:
                    result[key] = torch.einsum('ij,bjhw->bihw', matrices[key].to(x), centered) + mean
        return result
    return transform

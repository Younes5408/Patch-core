"""Étage 1 : des images aux scores, pour une liste d'images d'une catégorie."""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
import torch

from lightshift.data.loading import CROP, load_image
from lightshift.data.mvtec import Sample
from lightshift.data.shifts import REFERENCE, Condition, apply_shift, image_seed
from lightshift.features.stats import ChannelStats
from lightshift.patchcore.coreset import greedy_coreset
from lightshift.patchcore.embed import patch_embeddings
from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores

FeatureTransform = Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
BankAugment = Callable[[torch.Tensor, str], list[torch.Tensor]]


def _batches(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _embed(images: list[torch.Tensor], extractor,
           feature_transform: FeatureTransform | None) -> tuple[torch.Tensor, tuple[int, int]]:
    features = extractor(torch.stack(images))
    if feature_transform is not None:
        features = feature_transform(features)
    return patch_embeddings(features)


def build_bank(samples: list[Sample], extractor, coreset_fraction: float, seed: int,
               batch_size: int = 8, feature_transform: FeatureTransform | None = None,
               bank_augment: BankAugment | None = None) -> MemoryBank:
    """Banque mémoire construite sur des images normales en éclairage de référence."""
    if not samples:
        raise ValueError("Aucune image pour construire la banque")
    chunks = []
    for batch in _batches(samples, batch_size):
        images = []
        for sample in batch:
            image = load_image(sample.path)
            images.extend(bank_augment(image, sample.image_id) if bank_augment else [image])
        descriptors, _ = _embed(images, extractor, feature_transform)
        chunks.append(descriptors.reshape(-1, descriptors.shape[-1]))
    descriptors = torch.cat(chunks)
    keep = greedy_coreset(descriptors, coreset_fraction, seed)
    return MemoryBank(descriptors[keep.to(descriptors.device)])


def score_images(samples: list[Sample], bank: MemoryBank, extractor,
                 condition: Condition = REFERENCE, seed: int = 0, batch_size: int = 8,
                 feature_transform: FeatureTransform | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scores image [N] et cartes d'anomalie [N, 224, 224] sous une condition d'éclairage.

    Le décalage de chaque image ne dépend que de (seed, condition, image_id) : ni l'ordre des
    images ni la taille des lots ne changent le résultat.
    """
    if not samples:
        return np.empty(0, dtype=np.float32), np.empty((0, CROP, CROP), dtype=np.float32)
    scores, maps = [], []
    for batch in _batches(samples, batch_size):
        images = [
            apply_shift(load_image(s.path), condition, image_seed(seed, condition, s.image_id))
            for s in batch
        ]
        descriptors, grid = _embed(images, extractor, feature_transform)
        patch = bank.patch_scores(descriptors.reshape(-1, descriptors.shape[-1])).reshape(len(batch), -1)
        scores.append(image_scores(patch).cpu().numpy())
        maps.append(anomaly_maps(patch, grid, out_size=CROP))
    return np.concatenate(scores), np.concatenate(maps)


def channel_stats(samples: list[Sample], extractor, condition: Condition = REFERENCE, seed: int = 0,
                  batch_size: int = 8) -> pd.DataFrame:
    """Statistiques par canal de layer2, layer3 et des descripteurs de patchs, sous une condition.

    Même décalage par image que `score_images` : le résultat ne dépend ni de l'ordre ni des lots.
    """
    if not samples:
        raise ValueError("Aucune image pour calculer les statistiques de canal")
    stats = ChannelStats()
    for batch in _batches(samples, batch_size):
        images = torch.stack([
            apply_shift(load_image(s.path), condition, image_seed(seed, condition, s.image_id))
            for s in batch
        ])
        features = extractor(images)
        for layer in ("layer2", "layer3"):
            stats.update(layer, features[layer], channel_dim=1)
        descriptors, _ = patch_embeddings(features)
        stats.update("patch", descriptors, channel_dim=-1)
    return stats.to_frame()

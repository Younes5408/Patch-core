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
Preprocess = Callable[[torch.Tensor], torch.Tensor]


def _batches(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _load(sample: Sample, extractor) -> torch.Tensor:
    """Image à la taille d'entrée du backbone (224 px par défaut, 448 px pour DINOv2)."""
    return load_image(sample.path, getattr(extractor, "resize", 256), getattr(extractor, "crop", CROP))


def _prep(im: torch.Tensor, preprocess: Preprocess | None) -> torch.Tensor:
    return preprocess(im) if preprocess is not None else im


def _shifted(batch: list[Sample], extractor, condition: Condition, seed: int,
             preprocess: Preprocess | None) -> list[torch.Tensor]:
    """Décalage d'éclairage, puis B0 éventuel : B0 ne voit que l'image décalée, comme en production."""
    return [_prep(apply_shift(_load(s, extractor), condition, image_seed(seed, condition, s.image_id)),
                  preprocess) for s in batch]


def _embed(images: list[torch.Tensor], extractor,
           feature_transform: FeatureTransform | None) -> tuple[torch.Tensor, tuple[int, int]]:
    ft = extractor(torch.stack(images))
    if feature_transform is not None:
        ft = feature_transform(ft)
    return patch_embeddings(ft)


def build_bank(samples: list[Sample], extractor, coreset_fraction: float, seed: int,
               batch_size: int = 8, feature_transform: FeatureTransform | None = None,
               bank_augment: BankAugment | None = None, preprocess: Preprocess | None = None) -> MemoryBank:
    """Banque mémoire construite sur des images normales en éclairage de référence."""
    if not samples:
        raise ValueError("Aucune image pour construire la banque")
    ch = []
    for bt in _batches(samples, batch_size):
        ims = []
        for s in bt:
            im = _load(s, extractor)
            ims.extend(_prep(x, preprocess) for x in (bank_augment(im, s.image_id) if bank_augment else [im]))
        ds, _ = _embed(ims, extractor, feature_transform)
        ch.append(ds.reshape(-1, ds.shape[-1]))
    ds = torch.cat(ch)
    kp = greedy_coreset(ds, coreset_fraction, seed)
    return MemoryBank(ds[kp.to(ds.device)])


def score_images(samples: list[Sample], bank: MemoryBank, extractor,
                 condition: Condition = REFERENCE, seed: int = 0, batch_size: int = 8,
                 feature_transform: FeatureTransform | None = None,
                 preprocess: Preprocess | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scores image [N] et cartes d'anomalie [N, 224, 224] sous une condition d'éclairage.

    Le décalage de chaque image ne dépend que de (seed, condition, image_id) : ni l'ordre des
    images ni la taille des lots ne changent le résultat. Les cartes sont toujours rendues en
    224 × 224, la taille des masques, quel que soit le backbone.
    """
    if not samples:
        return np.empty(0, dtype=np.float32), np.empty((0, CROP, CROP), dtype=np.float32)
    sc, mp = [], []
    for bt in _batches(samples, batch_size):
        ds, gd = _embed(_shifted(bt, extractor, condition, seed, preprocess), extractor, feature_transform)
        pt = bank.patch_scores(ds.reshape(-1, ds.shape[-1])).reshape(len(bt), -1)
        sc.append(image_scores(pt).cpu().numpy())
        mp.append(anomaly_maps(pt, gd, out_size=CROP))
    return np.concatenate(sc), np.concatenate(mp)


def channel_stats(samples: list[Sample], extractor, condition: Condition = REFERENCE, seed: int = 0,
                  batch_size: int = 8, preprocess: Preprocess | None = None) -> pd.DataFrame:
    """Statistiques par canal de chaque carte du backbone et des descripteurs de patchs, sous une condition.

    Cartes layer2 et layer3 pour WideResNet-50, « last » pour DINOv2. Même décalage par image que
    `score_images` : le résultat ne dépend ni de l'ordre ni des lots.
    """
    if not samples:
        raise ValueError("Aucune image pour calculer les statistiques de canal")
    cs = ChannelStats()
    for bt in _batches(samples, batch_size):
        ft = extractor(torch.stack(_shifted(bt, extractor, condition, seed, preprocess)))
        for ly, m in ft.items():
            cs.update(ly, m, channel_dim=1)
        ds, _ = patch_embeddings(ft)
        cs.update("patch", ds, channel_dim=-1)
    return cs.to_frame()

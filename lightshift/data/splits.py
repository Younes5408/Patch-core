"""Découpage banque / calibration / test et garde-fou anti-fuite."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lightshift.data.mvtec import Sample


@dataclass(frozen=True)
class Split:
    bank_ids: tuple[str, ...]
    calib_ids: tuple[str, ...]
    test_ids: tuple[str, ...]


def reserve_size(n_train: int, cap: int = 50) -> int:
    """Taille de la réserve de calibration : min(cap, n_train // 3)."""
    return min(cap, n_train // 3)


def assert_disjoint(split: Split) -> None:
    """Lève ValueError si un identifiant apparaît deux fois ou dans deux groupes."""
    groups = {"banque": split.bank_ids, "calibration": split.calib_ids, "test": split.test_ids}
    for name, ids in groups.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"Fuite de données : identifiants dupliqués dans {name}")
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            common = set(groups[first]) & set(groups[second])
            if common:
                raise ValueError(
                    f"Fuite de données : {len(common)} image(s) partagée(s) entre {first} et {second}, "
                    f"par exemple {sorted(common)[0]}"
                )


def make_split(samples: list[Sample], reserve: int, seed: int) -> Split:
    """Tire `reserve` images normales d'entraînement pour la calibration ; le reste forme la banque."""
    if any(s.label != 0 for s in samples if s.split == "train"):
        raise ValueError("Le jeu d'entraînement contient des images anormales")
    train = sorted(s.image_id for s in samples if s.split == "train")
    test = sorted(s.image_id for s in samples if s.split == "test")
    if not 0 <= reserve < len(train):
        raise ValueError(f"Réserve invalide : {reserve} pour {len(train)} images d'entraînement")
    perm = np.random.default_rng(seed).permutation(len(train))
    calib = sorted(train[i] for i in perm[:reserve])
    bank = sorted(train[i] for i in perm[reserve:])
    split = Split(tuple(bank), tuple(calib), tuple(test))
    assert_disjoint(split)
    return split
